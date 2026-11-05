"""Replay source, evidence, and manually judged answer metrics from JSONL.

This new inspection utility does not implement the missing four historical
retrievers or infer scientific correctness with string matching. Both macro
source recall and any-source hit rate are reported because the manuscript does
not establish their equivalence for multi-source questions.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def compact(text):
    return " ".join(text.split())


def span_present(span, chunks):
    needle = compact(span["text"])
    return bool(needle) and any(
        c["arxiv_id"] == span["arxiv_id"] and needle in compact(c["text"])
        for c in chunks
    )


def mean(items):
    return sum(items) / len(items) if items else None


def _judge(row, name):
    value = row.get(name)
    if value is not None and type(value) is not bool:
        raise ValueError(f"{name} must be boolean or null")
    return value


def score(benchmark, runs):
    gold = {q["question_id"]: q for q in benchmark}
    if not gold or len(gold) != len(benchmark):
        raise ValueError("Benchmark must be nonempty with unique question_id values")
    for q in benchmark:
        if not q["supporting_arxiv_ids"] or not q["evidence_spans"]:
            raise ValueError("Every question needs source identifiers and evidence spans")
        if any(not compact(s["text"]) or s["arxiv_id"] not in q["supporting_arxiv_ids"] for s in q["evidence_spans"]):
            raise ValueError("Evidence must be nonempty and belong to a gold source")
    grouped = defaultdict(list)
    seen = set()
    for r in runs:
        key = (r["system"], r["question_id"])
        if key in seen or r["question_id"] not in gold:
            raise ValueError(f"Duplicate or unknown run: {key}")
        seen.add(key)
        if type(r["abstained"]) is not bool:
            raise ValueError("abstained must be boolean")
        if r["abstained"] and _judge(r, "answer_correct") is True:
            raise ValueError("An abstention cannot be a correct answered question")
        grouped[r["system"]].append(r)
    if not grouped:
        raise ValueError("No runs were supplied")
    report = {"metric_contract": "portable-replay-v1; not a historical reproduction", "systems": {}}
    for system, rows in sorted(grouped.items()):
        if {r["question_id"] for r in rows} != set(gold):
            raise ValueError(f"Incomplete question coverage for {system}")
        per_question = []
        for r in rows:
            q = gold[r["question_id"]]
            chunks = r["retrieved_chunks"]
            sources = list(dict.fromkeys(c["arxiv_id"] for c in chunks))
            expected = set(q["supporting_arxiv_ids"])
            spans = q["evidence_spans"]
            ranks = [i + 1 for i, s in enumerate(sources) if s in expected]
            ev = [span_present(s, chunks[:10]) for s in spans]
            context_hits = [span_present(s, r["context_chunks"]) for s in spans]
            correct = False if r["abstained"] else _judge(r, "answer_correct")
            grounded = None if r["abstained"] else _judge(r, "grounded")
            item = {
                "question_id": r["question_id"],
                "question_type": q.get("question_type", "unspecified"),
                "reciprocal_rank": 1 / min(ranks) if ranks else 0.0,
                "evidence_recall_at_10": mean(ev),
                "evidence_hit_at_10": float(any(ev)),
                "gold_evidence_in_context": any(context_hits),
                "abstained": r["abstained"],
                "answer_correct": correct,
                "grounded": grounded,
            }
            for k in (1, 5):
                hits = len(expected.intersection(sources[:k]))
                item[f"source_recall_at_{k}"] = hits / len(expected)
                item[f"source_hit_at_{k}"] = float(hits > 0)
            per_question.append(item)

        def aggregate(items):
            numeric = ["source_recall_at_1", "source_recall_at_5", "source_hit_at_1", "source_hit_at_5", "reciprocal_rank", "evidence_recall_at_10", "evidence_hit_at_10"]
            nonabstain = [x for x in items if not x["abstained"]]
            conditional = [x for x in items if x["gold_evidence_in_context"]]
            def complete_mean(xs, key):
                return mean([x[key] for x in xs]) if xs and all(x[key] is not None for x in xs) else None
            return {
                "n_questions": len(items),
                **{key: mean([x[key] for x in items]) for key in numeric},
                "answer_accuracy": complete_mean(items, "answer_correct"),
                "groundedness_non_abstaining": complete_mean(nonabstain, "grounded"),
                "abstention_rate": mean([x["abstained"] for x in items]),
                "conditional_answer_accuracy": complete_mean(conditional, "answer_correct"),
                "n_non_abstaining": len(nonabstain),
                "n_gold_evidence_in_context": len(conditional),
                "n_answer_judgments_missing": sum(x["answer_correct"] is None for x in items),
                "n_grounding_judgments_missing": sum(x["grounded"] is None for x in nonabstain),
            }
        types = sorted({x["question_type"] for x in per_question})
        report["systems"][system] = {
            "aggregate": aggregate(per_question),
            "by_question_type": {t: aggregate([x for x in per_question if x["question_type"] == t]) for t in types},
            "per_question": per_question,
        }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    result = score(read_jsonl(a.benchmark), read_jsonl(a.runs))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
