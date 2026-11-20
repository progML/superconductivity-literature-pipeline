"""Review templates and metrics bound to immutable experiment outputs.

Groundedness is an expert judgment over non-abstaining answers. Missing labels
remain pending, never implicitly true. Extraction linkage is judged separately
for each system's fresh prediction; old gold.link_ok is not copied across.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from experiments import SYSTEMS
from experiments.common import digest_file, finite, formula_key, load_gold, load_questions, object_digest, read_jsonl, source_state, write_json
from tools.score_qa import score as replay_qa


def _load_run(directory, filename, data_path, data_hash_field):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if object_digest(manifest["identity"]) != manifest.get("experiment_id"):
        raise ValueError("The experiment manifest identity has been edited")
    if manifest.get("status") != "complete":
        raise ValueError("The experiment must finish before review or scoring")
    if manifest["identity"].get(data_hash_field) != digest_file(data_path):
        raise ValueError("Annotations/questions changed since the experiment; use the original version")
    rows = read_jsonl(directory / filename)
    if len(rows) != manifest.get("expected_records"):
        raise ValueError("Incomplete experiment output")
    for row in rows:
        if row.get("experiment_id") != manifest.get("experiment_id") or row.get("output_sha256") != object_digest({k: v for k, v in row.items() if k != "output_sha256"}):
            raise ValueError("A run record is foreign or has been edited")
    return manifest, rows


def _csv_write(path, fields, rows):
    path = Path(path)
    if path.exists():
        raise ValueError("Refusing to overwrite an existing review file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _boolean(raw):
    if raw is None or not raw.strip():
        return None
    raw = raw.strip().lower()
    if raw not in {"true", "false"}:
        raise ValueError("Judgments must be true, false or blank")
    return raw == "true"


def _judgments(path, records, id_field, flags):
    by_id = {row[id_field]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate prediction/run identifiers")
    labels = {}
    if path is None:
        return labels
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            identifier = row.get(id_field)
            if identifier not in by_id or identifier in labels:
                raise ValueError("Review contains an unknown or duplicate identifier")
            record = by_id[identifier]
            if row.get("output_sha256") != record["output_sha256"] or row.get("system") != record["system"]:
                raise ValueError("Review labels do not match this exact system output")
            values = {flag: _boolean(row.get(flag)) for flag in flags}
            if any(v is not None for v in values.values()) and not (row.get("reviewer") or "").strip():
                raise ValueError("A reviewer identifier is required for nonempty judgments")
            labels[identifier] = values
    return labels


def qa_review(questions_path, run_dir, output):
    manifest, rows = _load_run(run_dir, "runs.jsonl", questions_path, "questions_sha256")
    questions = {q["question_id"]: q for q in load_questions(questions_path, manifest["identity"]["dataset_kind"] == "software_fixture")}
    fields = ["run_id", "output_sha256", "system", "question_id", "question", "reference_answer", "answer", "abstained", "actual_context", "answer_correct", "grounded", "reviewer", "notes"]
    review = []
    for row in rows:
        q = questions[row["question_id"]]
        review.append({"run_id": row["run_id"], "output_sha256": row["output_sha256"], "system": row["system"], "question_id": row["question_id"],
                       "question": q["question"], "reference_answer": q["reference_answer"], "answer": row["answer"],
                       "abstained": str(row["abstained"]).lower(), "actual_context": row["generation_request"]["prompt"],
                       "answer_correct": "", "grounded": "", "reviewer": "", "notes": ""})
    _csv_write(output, fields, review)


def _rate(value):
    return "pending / n/a" if value is None else f"{100 * value:.1f}%"


def qa_metrics(questions_path, run_dir, judgments, output, allow_pending=False):
    manifest, records = _load_run(run_dir, "runs.jsonl", questions_path, "questions_sha256")
    fixture = manifest["identity"]["dataset_kind"] == "software_fixture"
    questions = load_questions(questions_path, fixture)
    labels = _judgments(judgments, records, "run_id", ("answer_correct", "grounded"))
    scored = []
    for record in records:
        label = labels.get(record["run_id"], {})
        scored.append({**record, "answer_correct": label.get("answer_correct"), "grounded": label.get("grounded")})
    if {r["system"] for r in scored} != set(SYSTEMS):
        raise ValueError("The comparison requires exactly all four declared retrieval systems")
    report = replay_qa(questions, scored)
    pending = sum(s["aggregate"]["n_grounding_judgments_missing"] for s in report["systems"].values())
    if pending and not allow_pending:
        raise ValueError(f"{pending} non-abstaining answers still need expert groundedness labels; use --allow-pending only for a preliminary retrieval report")
    report.update(experiment_id=manifest["experiment_id"], dataset_kind=manifest["identity"]["dataset_kind"],
                  input_audit=manifest["identity"]["input_audit"],
                  status="pending_grounding" if pending else "grounding_complete", historical_tables_reproduced=False,
                  judgments_sha256=digest_file(judgments) if judgments else None, scoring_source=source_state())
    write_json(output, report)
    lines = ["# Newly executed QA evaluation", "", "These tables are calculated from saved outputs and judgments; they are not a transcription of the article.", "",
             f"Dataset kind: `{report['dataset_kind']}`. Status: `{report['status']}`.", "",
             "| System | Questions | Source Recall@1 | Source Recall@5 | Any-source Hit@5 | MRR | Evidence Recall@10 | Evidence Hit@10 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in SYSTEMS:
        a = report["systems"][name]["aggregate"]
        lines.append(f"| {name} | {a['n_questions']} | {_rate(a['source_recall_at_1'])} | {_rate(a['source_recall_at_5'])} | {_rate(a['source_hit_at_5'])} | {a['reciprocal_rank']:.3f} | {_rate(a['evidence_recall_at_10'])} | {_rate(a['evidence_hit_at_10'])} |")
    lines.extend(["", "| System | Answer accuracy | Groundedness | Abstention | Non-abstaining answers | Conditional accuracy | Questions with gold evidence in context |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for name in SYSTEMS:
        a = report["systems"][name]["aggregate"]
        lines.append(f"| {name} | {_rate(a['answer_accuracy'])} | {_rate(a['groundedness_non_abstaining'])} | {_rate(a['abstention_rate'])} | {a['n_non_abstaining']} | {_rate(a['conditional_answer_accuracy'])} | {a['n_gold_evidence_in_context']} |")
    Path(output).with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def extraction_review(gold_path, run_dir, output):
    manifest, rows = _load_run(run_dir, "predictions.jsonl", gold_path, "gold_sha256")
    gold = {g["record_id"]: g for g in load_gold(gold_path, manifest["identity"]["dataset_kind"] == "software_fixture")}
    fields = ["prediction_id", "output_sha256", "system", "record_id", "arxiv_id", "material_gold", "tc_gold", "material_prediction", "tc_prediction", "selected_evidence", "link_ok", "reviewer", "notes"]
    review = []
    for row in rows:
        g = gold[row["record_id"]]
        review.append({"prediction_id": row["prediction_id"], "output_sha256": row["output_sha256"], "system": row["system"], "record_id": row["record_id"],
                       "arxiv_id": row["arxiv_id"], "material_gold": g["material_gold"], "tc_gold": g.get("tc_gold"),
                       "material_prediction": json.dumps(row["material"], ensure_ascii=False), "tc_prediction": row.get("tc_K"),
                       "selected_evidence": row.get("tc_evidence"), "link_ok": "", "reviewer": "", "notes": ""})
    _csv_write(output, fields, review)


def extraction_metrics(gold_path, run_dir, judgments, output, tolerance=8.0, allow_pending=False):
    tolerance = finite(tolerance, "Tc tolerance")
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative")
    manifest, predictions = _load_run(run_dir, "predictions.jsonl", gold_path, "gold_sha256")
    gold = load_gold(gold_path, manifest["identity"]["dataset_kind"] == "software_fixture")
    by_id = {g["record_id"]: g for g in gold}
    labels = _judgments(judgments, predictions, "prediction_id", ("link_ok",))
    expected = {(s, g["record_id"]) for g in gold for s in ("full", "regex")}
    if {(p["system"], p["record_id"]) for p in predictions} != expected or len(predictions) != len(expected):
        raise ValueError("Extraction requires exactly one full and regex prediction per gold material")
    systems = {}
    pending = 0
    for system in ("full", "regex"):
        detail = []
        for prediction in [p for p in predictions if p["system"] == system]:
            g = by_id[prediction["record_id"]]
            accepted = {formula_key(g["material_gold"]), *(formula_key(a) for a in g.get("aliases", []))}
            material = prediction.get("material") or []
            if not isinstance(material, list):
                raise ValueError("Predicted material must be an ordered list")
            # Primary-object accuracy uses the first selected material, not any
            # comparison compound that happens to occur elsewhere in the list.
            material_ok = bool(material) and formula_key(material[0]) in accepted
            tc_gold = g.get("tc_gold")
            tc_pred = prediction.get("tc_K")
            if tc_pred is not None:
                tc_pred = finite(tc_pred, "predicted Tc")
            tc_ok = None if tc_gold is None else tc_pred is not None and abs(tc_pred - float(tc_gold)) <= tolerance
            link_ok = labels.get(prediction["prediction_id"], {}).get("link_ok")
            # A known-wrong material or temperature is already a wrong pair.
            pair_ok = None if tc_gold is None else False if not material_ok or not tc_ok else link_ok
            detail.append({"record_id": prediction["record_id"], "material_ok": material_ok, "tc_ok": tc_ok,
                           "pair_ok": pair_ok, "primary_positive": g.get("primary_positive", False), "hard_case": g.get("hard_case", False)})
        def aggregate(rows):
            confirmed = [x for x in rows if x["tc_ok"] is not None]
            missing = sum(x["pair_ok"] is None for x in confirmed)
            return {"n_materials": len(rows), "n_confirmed_tc": len(confirmed), "n_pair_judgments_pending": missing,
                    "material_accuracy": sum(x["material_ok"] for x in rows) / len(rows) if rows else None,
                    "tc_accuracy": sum(x["tc_ok"] for x in confirmed) / len(confirmed) if confirmed else None,
                    "pair_accuracy": sum(x["pair_ok"] for x in confirmed) / len(confirmed) if confirmed and not missing else None}
        overall = aggregate(detail)
        pending += overall["n_pair_judgments_pending"]
        systems[system] = {"all_materials": overall, "primary_positive": aggregate([x for x in detail if x["primary_positive"]]),
                           "hard_cases_diagnostic": aggregate([x for x in detail if x["hard_case"]]), "per_record": detail}
    if pending and not allow_pending:
        raise ValueError(f"{pending} numerically/material-matching predictions still need expert linkage labels")
    report = {"experiment_id": manifest["experiment_id"], "dataset_kind": manifest["identity"]["dataset_kind"],
              "status": "pending_linkage" if pending else "linkage_complete", "tc_tolerance_K": tolerance,
              "material_policy": "first selected material; case-preserving typography normalization and expert-approved aliases",
              "historical_tables_reproduced": False, "scoring_source": source_state(), "judgments_sha256": digest_file(judgments) if judgments else None, "systems": systems}
    write_json(output, report)
    lines = ["# Newly executed extraction evaluation", "", "Only full versus regex is evaluated. Primary-set membership is read from gold, never inferred from successes.", "",
             f"Dataset kind: `{report['dataset_kind']}`. Status: `{report['status']}`.", "",
             "| System | Subset | Materials | Confirmed Tc | Material accuracy | Tc accuracy | Pair accuracy |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for system in ("full", "regex"):
        for subset in ("all_materials", "primary_positive"):
            a = systems[system][subset]
            lines.append(f"| {system} | {subset} | {a['n_materials']} | {a['n_confirmed_tc']} | {_rate(a['material_accuracy'])} | {_rate(a['tc_accuracy'])} | {_rate(a['pair_accuracy'])} |")
    Path(output).with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("review-qa", "score-qa", "review-extraction", "score-extraction"):
        child = sub.add_parser(name)
        child.add_argument("--run-dir", type=Path, required=True)
        child.add_argument("--questions" if name.endswith("qa") else "--gold", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        if name.startswith("score"):
            child.add_argument("--judgments", type=Path)
            child.add_argument("--allow-pending", action="store_true")
        if name == "score-extraction":
            child.add_argument("--tolerance-k", type=float, default=8.0)
    a = parser.parse_args()
    if a.command == "review-qa":
        qa_review(a.questions, a.run_dir, a.output)
    elif a.command == "score-qa":
        qa_metrics(a.questions, a.run_dir, a.judgments, a.output, a.allow_pending)
    elif a.command == "review-extraction":
        extraction_review(a.gold, a.run_dir, a.output)
    else:
        extraction_metrics(a.gold, a.run_dir, a.judgments, a.output, a.tolerance_k, a.allow_pending)


if __name__ == "__main__":
    main()
