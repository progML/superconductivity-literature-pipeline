"""Run BM25/dense/hybrid/hybrid_fields with a fixed Qwen generator.

Default input is exactly 100 real annotated questions. Test fixtures require
an explicit flag and are labeled accordingly in the saved manifest.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from experiments import PROTOCOL_VERSION, SYSTEMS
from experiments.common import append_jsonl, digest_file, finite, load_questions, object_digest, prepare_run, read_jsonl, source_state, write_json
from experiments.generation import GenerationConfig, OllamaGenerator, PROMPT, build_context
from experiments.retrieval import FrozenCorpus, RetrievalConfig, retrieve_all


def load_config(path=None):
    config = json.loads(Path(path).read_text()) if path else {}
    if set(config) - {"protocol", "retrieval", "generation", "context"}:
        raise ValueError("Unknown evaluation configuration keys")
    if config.get("protocol", PROTOCOL_VERSION) != PROTOCOL_VERSION:
        raise ValueError("Unknown evaluation protocol version")
    retrieval = RetrievalConfig(**config.get("retrieval", {}))
    generation = GenerationConfig(**config.get("generation", {}))
    retrieval.validate()
    generation.validate()
    context = config.get("context", {"max_chars_per_chunk": 1200, "max_total_chars": 12000})
    if set(context) != {"max_chars_per_chunk", "max_total_chars"} or any(type(v) is not int or v <= 0 for v in context.values()):
        raise ValueError("Context character budgets must be positive integers")
    return retrieval, generation, context


def _vectors_digest(vectors):
    return hashlib.sha256(np.asarray(vectors, dtype="<f4").tobytes()).hexdigest()


def input_audit(questions, corpus):
    """Inspect gold coverage for diagnostics only; never alter retrieval inputs."""
    needed = {source for q in questions for source in q["supporting_arxiv_ids"]}
    texts = {}
    for source in sorted(needed):
        texts[source] = [" ".join(row[0].split()) for row in corpus.conn.execute("SELECT text FROM chunks WHERE arxiv_id = ?", (source,))]
    missing_spans = []
    total = 0
    for q in questions:
        for i, span in enumerate(q["evidence_spans"]):
            total += 1
            needle = " ".join(span["text"].split())
            if not any(needle in text for text in texts[span["arxiv_id"]]):
                missing_spans.append({"question_id": q["question_id"], "span_index": i, "arxiv_id": span["arxiv_id"]})
    return {"n_questions": len(questions), "question_type_counts": dict(Counter(q["question_type"] for q in questions)),
            "n_gold_sources": len(needed), "missing_gold_sources": sorted(s for s, t in texts.items() if not t),
            "n_gold_spans": total, "spans_absent_under_literal_chunk_matching": missing_spans}


def query_embeddings(questions, corpus, precomputed=None, device="cpu"):
    if precomputed:
        rows = read_jsonl(precomputed)
        by_id = {r["question_id"]: r for r in rows}
        if len(by_id) != len(rows) or set(by_id) != {q["question_id"] for q in questions}:
            raise ValueError("Precomputed query vectors must cover every question exactly once")
        for row in rows:
            if not isinstance(row.get("embedding"), list) or not row["embedding"]:
                raise ValueError("Query embedding must be a nonempty list")
            for component in row["embedding"]:
                finite(component, "query embedding component")
            if row.get("embedding_model") != corpus.manifest["embedding_model"]:
                raise ValueError("Query/passage embedding model identities differ")
            revision = corpus.manifest.get("embedding_revision")
            if revision is not None and row.get("embedding_revision") != revision:
                raise ValueError("Query/passage encoder revisions differ or the query revision is missing")
        result = np.asarray([by_id[q["question_id"]]["embedding"] for q in questions], dtype=np.float32)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(corpus.manifest["embedding_model"], device=device, revision=corpus.manifest.get("embedding_revision"))
        result = model.encode(["query: " + q["question"] for q in questions], batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        result = np.asarray(result, dtype=np.float32)
    if result.shape != (len(questions), corpus.manifest["dimensions"]) or not np.isfinite(result).all() or (np.linalg.norm(result, axis=1) == 0).any():
        raise ValueError("Invalid query embedding matrix")
    return result


def run(questions_path, snapshot, output, *, config_path=None, precomputed_queries=None,
        device="cpu", ollama_url="http://127.0.0.1:11434", expected_model_digest=None,
        fixture=False, resume=False, generator=None):
    questions_path, output = Path(questions_path), Path(output)
    questions = load_questions(questions_path, fixture)
    retrieval, generation, context = load_config(config_path)
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Output is not empty; use --resume only for the exact same experiment")
    corpus = FrozenCorpus(snapshot)
    try:
        if not fixture and (corpus.manifest["dimensions"] != 768 or corpus.manifest["embedding_model"] != "intfloat/multilingual-e5-base"):
            raise ValueError("The real-data protocol requires the 768-dimensional multilingual E5-base corpus used by this repository")
        model = generator or OllamaGenerator(ollama_url, generation, expected_model_digest)
        if model.config != generation:
            raise ValueError("Generator configuration differs from the declared common configuration")
        vector_cache = output / "query_vectors.npy"
        vectors = np.load(vector_cache, allow_pickle=False) if resume and vector_cache.exists() else query_embeddings(questions, corpus, precomputed_queries, device)
        if vectors.shape != (len(questions), corpus.manifest["dimensions"]) or not np.isfinite(vectors).all():
            raise ValueError("Cached query vector shape/components are invalid")
        identity = {
            "protocol": PROTOCOL_VERSION, "implementation": "newly_implemented_not_historical_runs",
            "dataset_kind": "software_fixture" if fixture else "author_provided_benchmark",
            "questions_sha256": digest_file(questions_path), "snapshot": corpus.manifest,
            "input_audit": input_audit(questions, corpus),
            "systems": list(SYSTEMS), "retrieval": asdict(retrieval), "generation": asdict(generation), "context": context,
            "prompt_template_sha256": object_digest(PROMPT), "model_digest": model.model_digest,
            "query_vectors_sha256": _vectors_digest(vectors),
            "query_input_sha256": digest_file(precomputed_queries) if precomputed_queries else None,
            "source": source_state(), "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        }
        experiment_id = prepare_run(output, identity, resume)
        if not vector_cache.exists():
            np.save(vector_cache, vectors, allow_pickle=False)
        ledger = output / "runs.jsonl"
        done = {}
        valid_keys = {(s, q["question_id"]) for s in SYSTEMS for q in questions}
        for row in read_jsonl(ledger) if ledger.exists() else []:
            key = (row.get("system"), row.get("question_id"))
            if key not in valid_keys or key in done or row.get("experiment_id") != experiment_id:
                raise ValueError("The existing ledger has duplicate, unknown or foreign records")
            if row.get("output_sha256") != object_digest({k: v for k, v in row.items() if k != "output_sha256"}):
                raise ValueError("A saved run record was edited; resume is not permitted")
            done[key] = row
        for qi, question in enumerate(questions):
            if all((system, question["question_id"]) in done for system in SYSTEMS):
                continue
            rankings = retrieve_all(corpus, question["question"], vectors[qi], retrieval)
            for system in SYSTEMS:
                key = (system, question["question_id"])
                if key in done:
                    continue
                selected = rankings[system]
                prompt, passed = build_context(question["question"], selected["chunks"], **context)
                generated = model.generate(prompt)
                row = {
                    "run_id": object_digest({"experiment": experiment_id, "question": question["question_id"], "system": system}),
                    "experiment_id": experiment_id, "question_id": question["question_id"], "system": system,
                    "question": question["question"], "retrieved_chunks": selected["chunks"], "context_chunks": passed,
                    "detected_filters": selected["filters"], "used_fallback": selected["used_fallback"],
                    **generated, "answer_correct": None, "grounded": None,
                }
                row["output_sha256"] = object_digest(row)
                append_jsonl(ledger, row)
                done[key] = row
        manifest = json.loads((output / "manifest.json").read_text())
        manifest.update(status="complete", completed_records=len(done), expected_records=len(valid_keys))
        write_json(output / "manifest.json", manifest)
        return list(done.values())
    finally:
        corpus.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--query-vectors", type=Path, help="Optional saved query vectors with question_id, embedding_model, embedding")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--expected-model-digest")
    parser.add_argument("--allow-small-fixture", action="store_true")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    rows = run(a.questions, a.snapshot, a.output, config_path=a.config, precomputed_queries=a.query_vectors,
               device=a.embedding_device, ollama_url=a.ollama_url, expected_model_digest=a.expected_model_digest,
               fixture=a.allow_small_fixture, resume=a.resume)
    print(f"Saved {len(rows)} generated records; expert grounding judgments are still required.")


if __name__ == "__main__":
    main()
