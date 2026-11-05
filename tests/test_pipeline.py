"""Small regression fixtures for the source pipeline, not an accuracy benchmark."""

from pathlib import Path
import io
import tarfile

import fitz
import pytest

from corpus.oai_suprcon_sync import classify_id, parse_records
from corpus.index_manifest_tars import iter_arxiv_ids_from_tar
from corpus.manifest_parser_sync import iter_manifest_rows
from supercond_extractor.cli import extract_local
from supercond_extractor.normalize import normalize_payload
from supercond_extractor.rag.chunker import split_text_into_chunks
from supercond_extractor.storage.s3_storage import arxiv_id_to_key, key_to_arxiv_id


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("identifier,month,lookup", [
    ("1409.3662", "1409", "1409.3662"),
    ("2301.12345", "2301", "2301.12345"),
    ("1409.3662v2", "1409", "1409.3662"),
    ("cond-mat/0101234", "0101", "cond-mat0101234"),
])
def test_arxiv_lookup_date(identifier, month, lookup):
    _, actual_month, actual_lookup = classify_id(identifier)
    assert (actual_month, actual_lookup) == (month, lookup)


@pytest.mark.parametrize("identifier", ["1409.3662", "supr-con/9609001", "cond-mat/0101234", "math/0301234", "hep-th/9901234"])
def test_s3_key_roundtrip(identifier):
    assert key_to_arxiv_id(arxiv_id_to_key(identifier)) == identifier


def test_oai_crosslisted_record_and_token():
    xml = '''<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords>
      <record><header><datestamp>2026-01-02</datestamp></header><metadata>
      <arXiv xmlns="http://arxiv.org/OAI/arXiv/"><id>1409.3662</id><title>Example title</title>
      <categories>cond-mat.mtrl-sci cond-mat.supr-con</categories></arXiv></metadata></record>
      <record><header><datestamp>2026-01-03</datestamp></header><metadata>
      <arXiv xmlns="http://arxiv.org/OAI/arXiv/"><id>1409.9999</id><title>Other</title>
      <categories>math.AG</categories></arXiv></metadata></record>
      <resumptionToken>next-page</resumptionToken></ListRecords></OAI-PMH>'''
    rows, token, date = parse_records(xml)
    assert len(rows) == 1 and rows[0][0] == "1409.3662"
    assert rows[0][4] == "1409" and token == "next-page"
    assert str(date) == "2026-01-03"


def test_manifest_streaming(tmp_path):
    p = tmp_path / "manifest.xml"
    p.write_text('''<manifest><file><filename>pdf/arXiv_pdf_1409_001.tar</filename>
      <yymm>1409</yymm><seq_num>1</seq_num><num_items>2</num_items><size>100</size>
      <timestamp>2026-01-02 03:04:05</timestamp></file></manifest>''')
    row, = list(iter_manifest_rows(str(p)))
    assert row[0] == "pdf/arXiv_pdf_1409_001.tar" and row[5] == 2
    assert row[7] == "2026-01-02T03:04:05+00:00"


def test_tar_member_indexing_ignores_nonpdf_and_directories():
    body = io.BytesIO()
    with tarfile.open(fileobj=body, mode="w") as tf:
        for name in ["1409/1409.3662.pdf", "1409/notes.txt", "old/cond-mat0101234.pdf"]:
            data = b"fixture"
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tf.addfile(item, io.BytesIO(data))
    class FakeS3:
        def get_object(self, **kwargs):
            assert kwargs["RequestPayer"] == "requester"
            return {"Body": io.BytesIO(body.getvalue())}
    assert list(iter_arxiv_ids_from_tar(s3=FakeS3(), tar_key="example.tar", request_payer=True)) == ["1409.3662", "cond-mat0101234"]


def test_synthetic_extraction_preserves_material_temperature_link():
    result = extract_local(ROOT / "examples/synthetic_mgb2.txt")
    assert result["status"] == "done"
    assert result["payload"]["material"] == ["MgB<sub>2</sub>"]
    assert result["payload"]["tc_K"] == 39.0
    assert "39 K" in result["payload"]["tc_evidence"]
    assert result["payload"]["tc_K"] != 750


def test_synthetic_pdf_extraction(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(45, 45, 550, 500),
                        "Experimental superconductivity in MgB2\n\nAbstract\n"
                        "We experimentally measured a bulk MgB2 sample.\n"
                        "MgB2 shows a superconducting transition at Tc = 39 K.", fontsize=11)
    path = tmp_path / "synthetic.pdf"
    doc.save(path)
    doc.close()
    result = extract_local(path)
    assert result["payload"]["tc_K"] == 39
    assert result["payload"]["material"] == ["MgB<sub>2</sub>"]


def test_scope_filter_is_distinct_from_tc_ablation(tmp_path):
    p = tmp_path / "pressure.txt"
    p.write_text("<TITLE>MgB2 under pressure</TITLE>\nPressure = 10 GPa. MgB2 has Tc = 39 K.")
    assert extract_local(p)["status"] == "filtered_pressure"
    assert extract_local(p, False)["scope_filters_applied"] is False


def test_jsonb_cleaning_and_chunk_tail():
    payload = normalize_payload({"material": ["MgB2\x00"], "tc_evidence": "A\x01 B"})
    assert "\x00" not in payload["material"][0]
    assert "\x01" not in payload["tc_evidence"]
    text = "A measurement sentence. " * 150 + "UNIQUE_FINAL_EVIDENCE"
    chunks = split_text_into_chunks(text, chunk_size=400, overlap=60)
    assert len(chunks) > 1 and chunks[-1].endswith("UNIQUE_FINAL_EVIDENCE")
    assert all(len(c) <= 400 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, -1), (100, 100)])
def test_chunk_parameter_validation(size, overlap):
    with pytest.raises(ValueError):
        split_text_into_chunks("abc", chunk_size=size, overlap=overlap)
