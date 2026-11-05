"""Inspection API contracts and static release integrity without external models."""

import ast
import importlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
from pglast import parse_sql
import yaml

import review_api
from supercond_extractor.rag.query_parser import QueryFilters


ROOT = Path(__file__).resolve().parents[1]


def test_all_active_modules_import_without_loading_model():
    for root in [ROOT / "corpus", ROOT / "supercond_extractor", ROOT / "tools"]:
        for path in root.rglob("*.py"):
            if path.name == "__init__.py":
                continue
            name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
            importlib.import_module(name)
    for name in ["orchestrator", "search", "rag_api", "review_api", "import_text_corpus"]:
        importlib.import_module(name)


def test_clean_install_sql_parses():
    for path in (ROOT / "sql").glob("*.sql"):
        assert parse_sql(path.read_text())


def test_citation_and_metadata_are_parseable():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert len(cff["authors"]) == 5 and "doi" not in cff
    for path in [*(ROOT / "data").rglob("*.json"), *(ROOT / "configs").glob("*.json"), *(ROOT / "provenance").glob("*.json")]:
        assert json.loads(path.read_text())


def test_all_python_source_parses():
    for path in ROOT.rglob("*.py"):
        if any(part in {"node_modules", ".venv", "build"} for part in path.parts):
            continue
        ast.parse(path.read_text())


def test_english_api_keeps_sources_when_generation_disabled(monkeypatch):
    class FakeConn:
        closed = False
        def close(self):
            self.closed = True
    conn = FakeConn()
    monkeypatch.setattr(review_api.psycopg2, "connect", lambda _: conn)
    metadata = {"title": "Synthetic material example", "material": ["MgB2"], "tc_K": 39}
    rows = [("synthetic-identifier", 0, "The synthetic sample MgB2 has a superconducting critical temperature of 39 K.", metadata, .1)]
    monkeypatch.setattr(review_api, "retrieve_rag_rows", lambda **kwargs: (rows, QueryFilters(), False))
    review_api.app.state.embedder = object()
    client = TestClient(review_api.app)
    response = client.post("/api/ask", json={"question": "What is Tc?", "use_llm": False, "include_context": True})
    assert response.status_code == 200 and conn.closed
    data = response.json()
    assert data["sources"][0]["source_id"] == "S1"
    assert "39 K" in data["context"] and "Question:" in data["context"]
    assert "disabled" in data["answer"]


def test_english_generation_request_has_fixed_options(monkeypatch):
    recorded = {}
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {"response": "A synthetic answer [S1]."}
    def post(url, **kwargs):
        recorded.update(kwargs)
        return Response()
    monkeypatch.setattr(review_api.requests, "post", post)
    assert "[S1]" in review_api.generate_answer("synthetic context")
    assert recorded["json"]["options"] == {"temperature": 0.0, "top_p": 1.0, "num_ctx": 8192, "num_predict": 512}
    assert recorded["json"]["stream"] is False
