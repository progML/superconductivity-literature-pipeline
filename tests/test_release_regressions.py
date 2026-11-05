"""Regression checks for chunk progress, error handling and environment checks."""

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import psycopg2

import review_api
from supercond_extractor.rag import indexer
from tools import check_environment


ROOT = Path(__file__).resolve().parents[1]


def test_long_unbroken_text_cannot_stall_chunking():
    # The old boundary at character 210 was shorter than the 250-character
    # overlap, resetting the cursor to zero indefinitely.
    code = (
        "import json; from supercond_extractor.rag.chunker import split_text_into_chunks; "
        "chunks=split_text_into_chunks('a'*210+' '+'b'*4000+' FINAL_MARKER'); "
        "print(json.dumps({'count':len(chunks),'tail':chunks[-1][-12:]}))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=5, check=True)
    data = json.loads(result.stdout)
    assert 1 < data["count"] < 10
    assert data["tail"] == "FINAL_MARKER"


def test_api_returns_service_error_if_connection_fails(monkeypatch):
    def connect(_):
        raise psycopg2.OperationalError("synthetic failure")
    monkeypatch.setattr(review_api.psycopg2, "connect", connect)
    result = TestClient(review_api.app).post("/api/ask", json={"question": "What is Tc?", "use_llm": False})
    assert result.status_code == 503


def test_failed_index_transaction_is_reset_before_persisting_failure(monkeypatch):
    events = []
    class Connection:
        def rollback(self):
            events.append("rollback")
    class Encoder:
        def __init__(self, config):
            pass
    monkeypatch.setattr(indexer, "fetch_papers_for_rag_index", lambda **kwargs: [{"arxiv_id": "synthetic"}])
    monkeypatch.setattr(indexer, "TextEmbedder", Encoder)
    def fail(**kwargs):
        events.append("transaction_failed")
        raise psycopg2.DatabaseError("synthetic SQL failure")
    monkeypatch.setattr(indexer, "upsert_rag_status_processing", fail)
    def record_failure(conn, arxiv_id, error_message):
        assert events[-1] == "rollback"
        events.append("failure_recorded")
    monkeypatch.setattr(indexer, "mark_rag_status_failed", record_failure)
    config = indexer.RagIndexConfig("example", "pdf/", None, 1, 10, 1600, 250, "synthetic", "cpu", 1, "synthetic")
    indexer.run_rag_index(conn=Connection(), s3=object(), config=config)
    assert events == ["transaction_failed", "rollback", "failure_recorded"]


def test_environment_reports_missing_dependencies(monkeypatch):
    def version(name):
        if name == "PyMuPDF":
            return "synthetic-version"
        raise check_environment.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(check_environment.metadata, "version", version)
    rows = check_environment.check_packages("core")
    assert rows == [{"package": "PyMuPDF", "status": "installed", "version": "synthetic-version"}, {"package": "tqdm", "status": "missing"}]
