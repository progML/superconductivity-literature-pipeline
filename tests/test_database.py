"""Clean PostgreSQL/pgvector contract test, opt-in through TEST_DATABASE_URL."""

import json
import os
from pathlib import Path

import psycopg2
import pytest

from corpus.manifest_parser_sync import copy_via_temp_csv
from corpus.oai_suprcon_sync import upsert_rows
from corpus.index_manifest_tars import claim_next_tar, bulk_insert_index, mark_done
from supercond_extractor.storage.postgres_storage import update_payload, update_status
from supercond_extractor.storage.rag_storage import replace_paper_chunks, upsert_rag_status_processing, mark_rag_status_done
from experiments.snapshot import from_postgres
from experiments.retrieval import FrozenCorpus


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Live PostgreSQL/pgvector not configured")
def test_clean_schema_and_cross_stage_persistence(tmp_path):
    root = Path(__file__).resolve().parents[1]
    conn = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
    try:
        with conn.cursor() as cur:
            cur.execute((root / "sql/001_pipeline_schema.sql").read_text())
            cur.execute((root / "sql/generic_rag_schema.sql").read_text())
        conn.commit()
        p = tmp_path / "manifest.xml"
        p.write_text('<manifest><file><filename>synthetic.tar</filename><yymm>1409</yymm><seq_num>1</seq_num><num_items>1</num_items></file></manifest>')
        assert copy_via_temp_csv(conn, str(p), False, True) == 1
        with conn.cursor() as cur:
            upsert_rows(cur, [("synthetic-db", "Synthetic title", "cond-mat.supr-con", "new", "1409", "synthetic-db", None, False, "{}")])
        conn.commit()
        assert claim_next_tar(conn, 1, "synthetic-worker") == ["synthetic.tar"]
        bulk_insert_index(conn, "synthetic.tar", ["synthetic-db"])
        mark_done(conn, "synthetic.tar", "synthetic-worker", 1)
        conn.commit()
        update_payload(conn, [("synthetic-db", json.dumps({"material": ["MgB2"], "material_status": "done", "tc_K": 39}))])
        update_status(conn, "synthetic-db", "done")
        upsert_rag_status_processing(conn, "synthetic-db", "pdf/synthetic-db.pdf", "synthetic", "synthetic")
        vector = "[" + ",".join(["1"] + ["0"] * 767) + "]"
        replace_paper_chunks(conn, "synthetic-db", [("synthetic-db", 0, "Synthetic evidence", vector, "{}", None, None, "synthetic", "synthetic")])
        mark_rag_status_done(conn, "synthetic-db", 1)
        with conn.cursor() as cur:
            cur.execute("SELECT embedding <=> %s::vector FROM paper_chunks WHERE arxiv_id = 'synthetic-db'", (vector,))
            assert cur.fetchone()[0] == pytest.approx(0)
        # Replacing with an empty list must remove stale chunks.
        replace_paper_chunks(conn, "synthetic-db", [])
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM paper_chunks WHERE arxiv_id = 'synthetic-db'")
            assert cur.fetchone()[0] == 0
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute("DELETE FROM arxiv_paper WHERE arxiv_id = 'synthetic-db'")
            cur.execute("DELETE FROM pdf_tar_manifest WHERE tar_key = 'synthetic.tar'")
        conn.commit()
        conn.close()


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Live PostgreSQL/pgvector not configured")
def test_evaluation_snapshot_from_live_pgvector(tmp_path, monkeypatch):
    """Exercise real vector serialization, repeatable-read export and FTS lookup."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    conn = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
    try:
        with conn.cursor() as cur:
            cur.execute((root / "sql/001_pipeline_schema.sql").read_text())
            cur.execute("INSERT INTO arxiv_paper(arxiv_id) VALUES ('synthetic-eval-db')")
        conn.commit()
        vector = "[" + ",".join(["1"] + ["0"] * 767) + "]"
        replace_paper_chunks(conn, "synthetic-eval-db", [("synthetic-eval-db", 0, "Synthetic MgB2 Tc = 39 K", vector,
                            json.dumps({"material": ["MgB2"], "tc_K": 39}), None, None, "synthetic", "intfloat/multilingual-e5-base")])
        result = from_postgres(tmp_path / "snapshot", embedding_revision="synthetic-test-revision")
        assert result["dimensions"] == 768
        assert result["embedding_model"] == "intfloat/multilingual-e5-base"
        assert result["origin"]["kind"] == "postgresql_repeatable_read"
        assert "postgresql://" not in json.dumps(result)
        corpus = FrozenCorpus(tmp_path / "snapshot")
        try:
            assert corpus.chunk(corpus.bm25("MgB2", 1)[0][0])["arxiv_id"] == "synthetic-eval-db"
            assert corpus.dense([1] + [0] * 767, 1)[0][1] == pytest.approx(1)
        finally:
            corpus.close()
        with conn.cursor() as cur:
            cur.execute("UPDATE paper_chunks SET embedding_model = 'synthetic-other' WHERE arxiv_id = 'synthetic-eval-db'")
            cur.execute("INSERT INTO arxiv_paper(arxiv_id) VALUES ('synthetic-eval-other')")
        conn.commit()
        replace_paper_chunks(conn, "synthetic-eval-other", [("synthetic-eval-other", 0, "Another synthetic chunk", vector, "{}", None, None,
                            "synthetic", "intfloat/multilingual-e5-base")])
        with pytest.raises(ValueError, match="encoder snapshot"):
            from_postgres(tmp_path / "mixed")
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute("DELETE FROM arxiv_paper WHERE arxiv_id IN ('synthetic-eval-db', 'synthetic-eval-other')")
        conn.commit()
        conn.close()
