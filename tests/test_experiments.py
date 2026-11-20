"""Synthetic software fixtures for the new experiment protocol, never paper data."""

import csv
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest
import requests
from jsonschema import Draft202012Validator

from experiments.common import QUESTION_TYPES, formula_key, load_gold, load_questions, read_jsonl
from experiments.evaluate import extraction_metrics, extraction_review, qa_metrics, qa_review
from experiments.generation import GenerationConfig, OllamaGenerator, build_context
from experiments.retrieval import FrozenCorpus, RetrievalConfig, reciprocal_rank_fusion, retrieve_all
from experiments.run_extraction import regex_extract, run as run_extraction
from experiments.run_qa import input_audit, query_embeddings, run as run_qa
from experiments.snapshot import from_jsonl


ROOT = Path(__file__).resolve().parents[1]


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def corpus_inputs(tmp_path):
    rows = [
        {"arxiv_id": "synthetic-A", "chunk_index": 0, "text": "Synthetic MgB2 shows a superconducting transition at Tc = 39 K.", "embedding": [1, 0, 0], "metadata": {"material_norm": ["mgb2"], "material": ["MgB2"], "tc_K": 39}},
        {"arxiv_id": "synthetic-A", "chunk_index": 1, "text": "Another synthetic MgB2 sample has a superconducting transition near 39 K.", "embedding": [.9, .1, 0], "metadata": {"material_norm": ["mgb2"], "tc_K": 39}},
        {"arxiv_id": "synthetic-B", "chunk_index": 0, "text": "Synthetic NbB2 has a superconducting critical temperature of 9.5 K.", "embedding": [0, 1, 0], "metadata": {"material_norm": ["nbb2"], "tc_K": 9.5}},
        {"arxiv_id": "synthetic-C", "chunk_index": 0, "text": "Synthetic ZrNi2Ga has a superconducting critical temperature of 2.9 K.", "embedding": [0, 0, 1], "metadata": {"material_norm": ["zrni2ga"], "tc_K": 2.9}},
    ]
    source = jsonl(tmp_path / "chunks.jsonl", rows)
    snapshot = tmp_path / "snapshot"
    from_jsonl(source, snapshot, "synthetic-encoder")
    questions = [
        {"question_id": "fixture-q1", "question": "What is the superconducting Tc of MgB2?", "reference_answer": "SECRET_GOLD_REFERENCE_A", "question_type": "tc_lookup", "supporting_arxiv_ids": ["synthetic-A"], "evidence_spans": [{"arxiv_id": "synthetic-A", "text": "Tc = 39 K"}]},
        {"question_id": "fixture-q2", "question": "What is the superconducting Tc of NbB2?", "reference_answer": "SECRET_GOLD_REFERENCE_B", "question_type": "tc_lookup", "supporting_arxiv_ids": ["synthetic-B"], "evidence_spans": [{"arxiv_id": "synthetic-B", "text": "9.5 K"}]},
    ]
    qpath = jsonl(tmp_path / "questions.jsonl", questions)
    vectors = jsonl(tmp_path / "queries.jsonl", [{"question_id": q["question_id"], "embedding_model": "synthetic-encoder", "embedding": v} for q, v in zip(questions, [[1, 0, 0], [0, 1, 0]])])
    return source, snapshot, qpath, vectors


@pytest.fixture
def ollama_stub():
    state = {"requests": [], "digest": "f" * 64, "fail_at": None, "bad_json": False, "prompt_tokens": 80, "response_model": "qwen2.5:7b-instruct"}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def emit(self, data, status=200):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_GET(self):
            assert self.path == "/api/tags"
            self.emit({"models": [{"name": "qwen2.5:7b-instruct", "digest": state["digest"]}]})
        def do_POST(self):
            assert self.path == "/api/generate"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(data)
            n = len(state["requests"])
            if state["fail_at"] == n:
                self.emit({"error": "synthetic transport failure"}, 500)
                return
            abstain = n % 4 == 0
            answer = {"answer": "Insufficient synthetic evidence." if abstain else "A synthetic answer [S1].", "abstained": abstain}
            self.emit({"model": state["response_model"], "response": "invalid JSON" if state["bad_json"] else json.dumps(answer),
                       "done": True, "prompt_eval_count": state["prompt_tokens"], "eval_count": 12})
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", state
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def test_frozen_snapshot_bm25_and_exact_dense(corpus_inputs):
    _, snapshot, _, _ = corpus_inputs
    corpus = FrozenCorpus(snapshot)
    try:
        assert corpus.chunk(corpus.bm25("MgB2", 10)[0][0])["arxiv_id"] == "synthetic-A"
        assert corpus.chunk(corpus.dense([0, 1, 0], 10)[0][0])["arxiv_id"] == "synthetic-B"
        assert corpus.bm25("NOT_A_TERM_IN_ANY_DOCUMENT", 10) == []
        assert len(corpus.dense([1, 1, 1], 10)) == 4
    finally:
        corpus.close()


def test_rrf_hand_calculation_and_stable_ties():
    result = reciprocal_rank_fusion([(0, 99), (1, 1)], [(1, .9), (0, .1)], k=60)
    assert result[0][0] == 0 and result[1][0] == 1
    assert result[0][1] == pytest.approx(1 / 61 + 1 / 62)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([(0, 1), (0, .5)])


def test_metadata_is_only_used_by_fields_variant(corpus_inputs):
    _, snapshot, _, _ = corpus_inputs
    corpus = FrozenCorpus(snapshot)
    try:
        result = retrieve_all(corpus, "Which materials have Tc above 30 K?", [0, 1, 0], RetrievalConfig(metadata_fallback_min=1))
        assert set(result) == {"bm25", "dense", "hybrid", "hybrid_fields"}
        assert result["dense"]["chunks"][0]["arxiv_id"] == "synthetic-B"
        assert {r["arxiv_id"] for r in result["hybrid_fields"]["chunks"]} == {"synthetic-A"}
        assert result["hybrid_fields"]["used_fallback"] is False
        assert all(not result[name]["filters"] for name in ("bm25", "dense", "hybrid"))
        fallback = retrieve_all(corpus, "MgB2 critical temperature", [1, 0, 0], RetrievalConfig(metadata_fallback_min=3))
        assert fallback["hybrid_fields"]["used_fallback"] is True
    finally:
        corpus.close()


def test_source_diversity_rule_is_identical_across_systems(corpus_inputs):
    corpus = FrozenCorpus(corpus_inputs[1])
    try:
        results = retrieve_all(corpus, "superconducting temperature", [1, 0, 0], RetrievalConfig(max_chunks_per_paper=1))
        for data in results.values():
            ids = [r["arxiv_id"] for r in data["chunks"]]
            assert len(ids) == len(set(ids))
    finally:
        corpus.close()


def test_snapshot_rejects_corruption_and_mixed_vectors(corpus_inputs, tmp_path):
    source, snapshot, _, _ = corpus_inputs
    with (snapshot / "embeddings.npy").open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        FrozenCorpus(snapshot)
    rows = read_jsonl(source)
    rows[1]["embedding"] = [1, 0]
    path = jsonl(tmp_path / "mixed.jsonl", rows)
    with pytest.raises(ValueError, match="dimensions"):
        from_jsonl(path, tmp_path / "bad_snapshot", "synthetic-encoder")
    assert not (tmp_path / "bad_snapshot/snapshot.json").exists()


@pytest.mark.parametrize("vector", [[0, 0, 0], [1, 0], [float("nan"), 1, 0]])
def test_invalid_query_vectors_are_rejected(corpus_inputs, vector):
    corpus = FrozenCorpus(corpus_inputs[1])
    try:
        with pytest.raises(ValueError):
            corpus.dense(vector, 10)
    finally:
        corpus.close()


def test_context_records_only_text_actually_passed():
    chunk = {"arxiv_id": "source", "chunk_index": 0, "text": "ABCDEFGHIJK GOLD_SPAN_AT_END"}
    prompt, passed = build_context("Question", [chunk], max_chars_per_chunk=5, max_total_chars=1000)
    assert passed[0]["text"] == "ABCDE"
    assert "GOLD_SPAN_AT_END" not in prompt
    assert "ABCDE" in prompt


@pytest.mark.parametrize("configuration", [GenerationConfig(model="another-model"), GenerationConfig(temperature=.1), GenerationConfig(num_predict=256)])
def test_fixed_generator_protocol_rejects_variant_specific_options(configuration):
    with pytest.raises(ValueError):
        configuration.validate()


def test_full_four_system_http_protocol_and_grounding(corpus_inputs, ollama_stub, tmp_path):
    _, snapshot, questions, vectors = corpus_inputs
    url, state = ollama_stub
    out = tmp_path / "qa"
    rows = run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url)
    assert len(rows) == 8 and len(state["requests"]) == 8
    options = [r["options"] for r in state["requests"]]
    assert all(o == {"temperature": 0.0, "top_p": 1.0, "num_ctx": 8192, "num_predict": 512, "seed": 42} for o in options)
    assert all(r["model"] == "qwen2.5:7b-instruct" for r in state["requests"])
    assert all("SECRET_GOLD_REFERENCE" not in r["prompt"] for r in state["requests"])
    assert all(r["grounded"] is None for r in rows)
    assert json.loads((out / "manifest.json").read_text())["identity"]["dataset_kind"] == "software_fixture"
    with pytest.raises(ValueError, match="groundedness"):
        qa_metrics(questions, out, None, tmp_path / "premature.json")
    report = qa_metrics(questions, out, None, tmp_path / "pending.json", True)
    assert report["status"] == "pending_grounding"
    assert report["systems"]["bm25"]["aggregate"]["groundedness_non_abstaining"] is None
    review = tmp_path / "qa_review.csv"
    qa_review(questions, out, review)
    with review.open(newline="") as f:
        labels = list(csv.DictReader(f))
    fields = list(labels[0])
    for label in labels:
        label["reviewer"] = "synthetic-reviewer"
        label["answer_correct"] = "false" if label["abstained"] == "true" else "true"
        label["grounded"] = "false" if label["system"] == "bm25" and label["question_id"] == "fixture-q2" else "true"
    with review.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(labels)
    report = qa_metrics(questions, out, review, tmp_path / "qa_metrics.json")
    bm25 = report["systems"]["bm25"]["aggregate"]
    assert bm25["n_non_abstaining"] == 2 and bm25["groundedness_non_abstaining"] == .5
    abstained = report["systems"]["hybrid_fields"]["aggregate"]
    assert abstained["n_non_abstaining"] == 0 and abstained["groundedness_non_abstaining"] is None
    assert (tmp_path / "qa_metrics.md").exists()
    # Completed resumption must make no additional generation request.
    run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url, resume=True)
    assert len(state["requests"]) == 8
    with pytest.raises(ValueError, match="Output is not empty"):
        run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url)


def test_interrupted_run_resumes_without_repeating_saved_generations(corpus_inputs, ollama_stub, tmp_path):
    _, snapshot, questions, vectors = corpus_inputs
    url, state = ollama_stub
    state["fail_at"] = 3
    out = tmp_path / "interrupted"
    with pytest.raises(requests.HTTPError):
        run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url)
    assert len(read_jsonl(out / "runs.jsonl")) == 2
    state["fail_at"] = None
    result = run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url, resume=True)
    assert len(result) == 8 and len(state["requests"]) == 9
    saved = read_jsonl(out / "runs.jsonl")
    assert len({r["run_id"] for r in saved}) == 8
    saved[0]["answer"] = "tampered"
    jsonl(out / "runs.jsonl", saved)
    with pytest.raises(ValueError, match="edited"):
        run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url, resume=True)


def test_model_digest_and_invalid_generation_fail_closed(ollama_stub):
    url, state = ollama_stub
    with pytest.raises(ValueError, match="digest"):
        OllamaGenerator(url, expected_digest="not-the-installed-model")
    generator = OllamaGenerator(url)
    state["bad_json"] = True
    with pytest.raises(ValueError):
        generator.generate("synthetic")
    state["bad_json"] = False
    state["prompt_tokens"] = 8192
    with pytest.raises(ValueError, match="token budget"):
        generator.generate("synthetic")
    state["prompt_tokens"] = 80
    state["response_model"] = "wrong-model"
    with pytest.raises(ValueError, match="response model"):
        generator.generate("synthetic")
    state["digest"] = "changed"
    with pytest.raises(ValueError, match="tag changed"):
        generator.generate("synthetic")


def test_real_dataset_counts_are_not_replaced_with_fixtures(corpus_inputs, tmp_path):
    with pytest.raises(ValueError, match="Expected 100"):
        load_questions(corpus_inputs[2])
    row = {"record_id": "fixture", "arxiv_id": "fixture", "material_gold": "MgB2", "tc_gold": 39}
    with pytest.raises(ValueError, match="Expected 59"):
        load_gold(jsonl(tmp_path / "one_gold.jsonl", [row]))


def test_material_normalization_does_not_conflate_elements_or_doping():
    assert formula_key("MgB<sub>2</sub>") == formula_key("MgB₂")
    assert formula_key("Co") != formula_key("CO")
    assert formula_key("Ca1-x") != formula_key("Ca1+x")


def test_extraction_full_vs_regex_null_tc_and_independent_linkage(tmp_path):
    (tmp_path / "a.txt").write_text((ROOT / "examples/synthetic_mgb2.txt").read_text())
    (tmp_path / "b.txt").write_text("<TITLE>Experimental superconductivity in NbB2</TITLE>\nA synthetic sample at pressure 10 GPa has Tc = 9.5 K.")
    (tmp_path / "c.txt").write_text("<TITLE>Study of ZrNi2Ga</TITLE>\nThis synthetic article studies bulk ZrNi2Ga without a confirmed transition value.")
    gold = jsonl(tmp_path / "gold.jsonl", [
        {"record_id": "A", "arxiv_id": "synthetic-A", "material_gold": "MgB2", "tc_gold": 39, "text_path": "a.txt", "link_ok": True, "primary_positive": True},
        {"record_id": "B", "arxiv_id": "synthetic-B", "material_gold": "NbB2", "tc_gold": 9.5, "text_path": "b.txt", "hard_case": True},
        {"record_id": "C", "arxiv_id": "synthetic-C", "material_gold": "ZrNi2Ga", "tc_gold": None, "text_path": "c.txt"},
    ])
    out = tmp_path / "extraction"
    rows = run_extraction(gold, out, fixture=True)
    assert len(rows) == 6
    full_a = next(p for p in rows if p["system"] == "full" and p["record_id"] == "A")
    assert full_a["tc_K"] == 39 and full_a["link_ok"] is None
    assert next(p for p in rows if p["system"] == "full" and p["record_id"] == "B")["status"] == "filtered_pressure"
    with pytest.raises(ValueError, match="linkage"):
        extraction_metrics(gold, out, None, tmp_path / "premature_extraction.json")
    pending = extraction_metrics(gold, out, None, tmp_path / "pending_extraction.json", allow_pending=True)
    assert pending["systems"]["full"]["all_materials"]["n_materials"] == 3
    assert pending["systems"]["full"]["all_materials"]["n_confirmed_tc"] == 2
    assert pending["systems"]["full"]["primary_positive"]["n_materials"] == 1
    review = tmp_path / "links.csv"
    extraction_review(gold, out, review)
    with review.open(newline="") as f:
        labels = list(csv.DictReader(f))
    fields = list(labels[0])
    for label in labels:
        label["reviewer"] = "synthetic-reviewer"
        label["link_ok"] = "true"
    with review.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(labels)
    report = extraction_metrics(gold, out, review, tmp_path / "extraction_metrics.json")
    assert report["status"] == "linkage_complete"
    assert report["systems"]["full"]["primary_positive"]["pair_accuracy"] == 1
    assert len(run_extraction(gold, out, fixture=True, resume=True)) == 6
    labels[0]["output_sha256"] = "wrong"
    with review.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(labels)
    with pytest.raises(ValueError, match="exact system output"):
        extraction_metrics(gold, out, review, tmp_path / "invalid.json")


def test_regex_baseline_is_context_free_and_temperature_fallback_is_declared():
    result = regex_extract("MgB2 has a magnetic transition at Tc = 100 K; another value is 39 K.")
    assert result["material"] == ["MgB2"] and result["tc_K"] == 100
    assert regex_extract("MgB2 was annealed at 750 K.")["tc_K"] == 750


def test_missing_extraction_source_fails_before_creating_output(tmp_path):
    gold = jsonl(tmp_path / "gold.jsonl", [{"record_id": "A", "arxiv_id": "x", "material_gold": "MgB2", "tc_gold": 39, "text_path": "does-not-exist.txt"}])
    with pytest.raises(ValueError, match="Missing source"):
        run_extraction(gold, tmp_path / "output", fixture=True)
    assert not (tmp_path / "output").exists()


def test_declared_article_composition_and_gold_denominators(tmp_path):
    questions = []
    for kind, count in QUESTION_TYPES.items():
        for _ in range(count):
            questions.append({"question_id": f"synthetic-q{len(questions)}", "question": "Synthetic question?",
                              "question_type": kind, "reference_answer": "Synthetic answer",
                              "supporting_arxiv_ids": ["synthetic-A"], "evidence_spans": [{"arxiv_id": "synthetic-A", "text": "Synthetic evidence"}]})
    path = jsonl(tmp_path / "hundred.jsonl", questions)
    assert len(load_questions(path)) == 100
    questions[-1]["question_type"] = "comparison"
    with pytest.raises(ValueError, match="question-type counts"):
        load_questions(jsonl(path, questions))
    gold = [{"record_id": f"synthetic-g{i}", "arxiv_id": f"synthetic-source{i}", "material_gold": "MgB2",
             "tc_gold": 39 if i < 46 else None, "primary_positive": i < 33} for i in range(59)]
    path = jsonl(tmp_path / "fiftynine.jsonl", gold)
    assert len(load_gold(path)) == 59
    gold[32]["primary_positive"] = False
    with pytest.raises(ValueError, match="33 explicitly"):
        load_gold(jsonl(path, gold))
    del gold[0]["tc_gold"]
    with pytest.raises(ValueError, match="explicitly annotated"):
        load_gold(jsonl(path, gold))


def test_query_gold_coverage_is_diagnostic_only(corpus_inputs):
    _, snapshot, qpath, _ = corpus_inputs
    corpus = FrozenCorpus(snapshot)
    try:
        questions = load_questions(qpath, fixture=True)
        questions[0]["supporting_arxiv_ids"] = ["absent-synthetic-source"]
        questions[0]["evidence_spans"] = [{"arxiv_id": "absent-synthetic-source", "text": "absent"}]
        audit = input_audit(questions, corpus)
        assert audit["missing_gold_sources"] == ["absent-synthetic-source"]
        assert len(audit["spans_absent_under_literal_chunk_matching"]) == 1
        # No gold source or answer is passed to the search function.
        assert retrieve_all(corpus, questions[0]["question"], [1, 0, 0], RetrievalConfig())["bm25"]["chunks"]
    finally:
        corpus.close()


def test_precomputed_encoder_identity_and_nonfinite_values(corpus_inputs):
    _, snapshot, qpath, vpath = corpus_inputs
    corpus = FrozenCorpus(snapshot)
    questions = load_questions(qpath, fixture=True)
    vectors = read_jsonl(vpath)
    try:
        vectors[0]["embedding_model"] = "wrong-encoder"
        with pytest.raises(ValueError, match="identities differ"):
            query_embeddings(questions, corpus, jsonl(vpath, vectors))
        vectors[0]["embedding_model"] = "synthetic-encoder"
        vectors[0]["embedding"][0] = True
        with pytest.raises(ValueError, match="finite number"):
            query_embeddings(questions, corpus, jsonl(vpath, vectors))
        vectors[0]["embedding"][0] = 1
        corpus.manifest["embedding_revision"] = "declared-revision"
        with pytest.raises(ValueError, match="revisions differ"):
            query_embeddings(questions, corpus, jsonl(vpath, vectors))
    finally:
        corpus.close()


def test_resume_rejects_changed_model_and_labels_reject_missing_reviewer(corpus_inputs, ollama_stub, tmp_path):
    _, snapshot, questions, vectors = corpus_inputs
    url, state = ollama_stub
    out = tmp_path / "qa"
    run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url)
    state["digest"] = "c" * 64
    with pytest.raises(ValueError, match="identity"):
        run_qa(questions, snapshot, out, precomputed_queries=vectors, fixture=True, ollama_url=url, resume=True)
    review = tmp_path / "review.csv"
    qa_review(questions, out, review)
    with review.open(newline="") as f:
        labels = list(csv.DictReader(f))
    labels[0]["grounded"] = "true"
    with review.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    with pytest.raises(ValueError, match="reviewer identifier"):
        qa_metrics(questions, out, review, tmp_path / "report.json")
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["identity"]["model_digest"] = "edited"
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest identity"):
        qa_review(questions, out, tmp_path / "bad.csv")


@pytest.mark.parametrize("materials,tc,link,expected", [
    (["MgB₂"], 47, True, (True, True, True)),
    (["MgB2"], 47.0001, True, (True, False, False)),
    (["NbB2", "MgB2"], 39, True, (False, True, False)),
    (["magnesium diboride"], 39, False, (True, True, False)),
])
def test_extraction_metric_boundaries_primary_selection_and_expert_aliases(tmp_path, monkeypatch, materials, tc, link, expected):
    source = tmp_path / "source.txt"
    source.write_text("Synthetic bulk MgB2 has superconducting Tc = 39 K.")
    gold = jsonl(tmp_path / "gold.jsonl", [{"record_id": "synthetic-boundary", "arxiv_id": "synthetic-boundary", "material_gold": "MgB2",
                                          "tc_gold": 39, "aliases": ["magnesium diboride"], "text_path": "source.txt", "primary_positive": True}])
    monkeypatch.setattr("experiments.run_extraction.extract_payload", lambda text: {"material": materials, "tc_K": tc})
    monkeypatch.setattr("experiments.run_extraction.normalize_payload", lambda payload: payload)
    out = tmp_path / "run"
    run_extraction(gold, out, fixture=True)
    review = tmp_path / "review.csv"
    extraction_review(gold, out, review)
    with review.open(newline="") as f:
        labels = list(csv.DictReader(f))
    for row in labels:
        row.update(link_ok=str(link if row["system"] == "full" else True).lower(), reviewer="synthetic-reviewer")
    with review.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    report = extraction_metrics(gold, out, review, tmp_path / "metrics.json")
    scored = report["systems"]["full"]["per_record"][0]
    assert (scored["material_ok"], scored["tc_ok"], scored["pair_ok"]) == expected


def test_cli_qa_and_extraction_workflows(corpus_inputs, ollama_stub, tmp_path):
    """Run real command parsing, file I/O and HTTP; the LLM is an explicit stub."""
    source, _, questions, vectors = corpus_inputs
    url, state = ollama_stub
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    def cli(module, *args):
        subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=tmp_path,
                       env=env, check=True, capture_output=True, text=True, timeout=30)
    snapshot = tmp_path / "cli_snapshot"
    cli("experiments.snapshot", "--chunks-jsonl", source, "--embedding-model", "synthetic-encoder", "--output", snapshot)
    out = tmp_path / "cli_qa"
    cli("experiments.run_qa", "--questions", questions, "--snapshot", snapshot, "--query-vectors", vectors,
        "--output", out, "--ollama-url", url, "--config", ROOT / "configs/evaluation.json", "--allow-small-fixture")
    assert len(state["requests"]) == 8
    cli("experiments.evaluate", "review-qa", "--questions", questions, "--run-dir", out, "--output", tmp_path / "cli_review.csv")
    cli("experiments.evaluate", "score-qa", "--questions", questions, "--run-dir", out, "--allow-pending", "--output", tmp_path / "cli_qa_report.json")
    assert json.loads((tmp_path / "cli_qa_report.json").read_text())["dataset_kind"] == "software_fixture"
    gold = jsonl(tmp_path / "gold.jsonl", [{"record_id": "synthetic-cli", "arxiv_id": "synthetic-A", "material_gold": "MgB2", "tc_gold": 39,
                                          "text_path": str(ROOT / "examples/synthetic_mgb2.txt")}])
    out = tmp_path / "cli_extraction"
    cli("experiments.run_extraction", "--gold", gold, "--output", out, "--allow-small-fixture")
    cli("experiments.evaluate", "review-extraction", "--gold", gold, "--run-dir", out, "--output", tmp_path / "cli_links.csv")
    cli("experiments.evaluate", "score-extraction", "--gold", gold, "--run-dir", out, "--allow-pending", "--output", tmp_path / "cli_extraction_report.json")
    assert json.loads((tmp_path / "cli_extraction_report.json").read_text())["systems"]["full"]["all_materials"]["n_materials"] == 1
    # Documented row contracts must accept the actual inputs and saved outputs.
    for schema_name, path in [("chunk", source), ("query_embedding", vectors), ("qa_question", questions),
                              ("qa_run", tmp_path / "cli_qa/runs.jsonl"), ("extraction_gold", gold),
                              ("extraction_run", out / "predictions.jsonl")]:
        validator = Draft202012Validator(json.loads((ROOT / "data/schemas" / (schema_name + ".schema.json")).read_text()))
        for row in read_jsonl(path):
            validator.validate(row)
