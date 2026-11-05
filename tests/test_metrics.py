"""Metric denominators, incomplete records and aligned screening contracts."""

import pytest

from tools.score_extraction import score as score_extraction
from tools.score_qa import score as score_qa
from tools.screen_materials import screen


def question():
    return {"question_id": "synthetic-q", "question_type": "comparison", "supporting_arxiv_ids": ["A", "B"],
            "evidence_spans": [{"arxiv_id": "A", "text": "Tc is 39 K"}, {"arxiv_id": "B", "text": "Tc is 2 K"}]}


def run():
    return {"question_id": "synthetic-q", "system": "synthetic-system", "retrieved_chunks": [
        {"arxiv_id": "X", "chunk_index": 0, "text": "Other evidence"},
        {"arxiv_id": "A", "chunk_index": 1, "text": "Tc is\n39 K."},
        {"arxiv_id": "A", "chunk_index": 2, "text": "Another passage"}],
        "context_chunks": [{"arxiv_id": "A", "chunk_index": 1, "text": "Tc is 39 K."}],
        "answer": "39 K", "abstained": False, "answer_correct": True, "grounded": True}


def test_multisource_recall_is_not_any_source_hit():
    a = score_qa([question()], [run()])["systems"]["synthetic-system"]["aggregate"]
    assert a["source_recall_at_5"] == .5 and a["source_hit_at_5"] == 1
    assert a["reciprocal_rank"] == .5 and a["evidence_recall_at_10"] == .5
    assert a["conditional_answer_accuracy"] == 1


def test_missing_judgments_produce_null_not_success():
    r = run()
    del r["answer_correct"], r["grounded"]
    a = score_qa([question()], [r])["systems"]["synthetic-system"]["aggregate"]
    assert a["answer_accuracy"] is None and a["groundedness_non_abstaining"] is None
    assert a["n_answer_judgments_missing"] == 1


def test_truncated_context_does_not_count_unpassed_evidence():
    r = run()
    r["context_chunks"][0]["text"] = "Tc is"
    a = score_qa([question()], [r])["systems"]["synthetic-system"]["aggregate"]
    assert a["n_gold_evidence_in_context"] == 0 and a["conditional_answer_accuracy"] is None


def test_abstention_denominator_excludes_groundedness():
    r = run()
    r.update(abstained=True, answer_correct=False, answer="Insufficient evidence")
    a = score_qa([question()], [r])["systems"]["synthetic-system"]["aggregate"]
    assert a["answer_accuracy"] == 0 and a["abstention_rate"] == 1
    assert a["groundedness_non_abstaining"] is None


def test_duplicate_and_incomplete_runs_fail():
    with pytest.raises(ValueError):
        score_qa([question()], [run(), run()])
    q2 = question()
    q2["question_id"] = "missing"
    with pytest.raises(ValueError):
        score_qa([question(), q2], [run()])


def test_numeric_temperature_match_requires_material_link():
    gold = [{"record_id": "x", "tc_gold": 39.0}]
    pred = [{"record_id": "x", "system": "synthetic", "tc_K": 39.0, "material_ok": True, "link_ok": False}]
    result = score_extraction(gold, pred)["systems"]["synthetic"]
    assert result["tc_accuracy"] == 1 and result["pair_accuracy"] == 0


def test_tc_tolerance_is_explicit_and_absolute():
    g = [{"record_id": "x", "tc_gold": 1.5}]
    p = [{"record_id": "x", "system": "synthetic", "tc_K": 1.8, "material_ok": True, "link_ok": True}]
    assert score_extraction(g, p, 8)["systems"]["synthetic"]["pair_accuracy"] == 1
    assert score_extraction(g, p, .1)["systems"]["synthetic"]["pair_accuracy"] == 0


def test_screening_uses_median_and_strict_inequality():
    t = [{"material_id": "a", "tc_theory_K": 10}, {"material_id": "b", "tc_theory_K": 5}]
    e = [{"material_id": "a", "tc_K": v, "source_arxiv_id": str(i)} for i, v in enumerate([2, 12, 100])]
    e += [{"material_id": "b", "tc_K": 5, "source_arxiv_id": "s"}]
    result = screen(t, e)
    assert result["n_matched"] == 2 and result["n_candidates"] == 1
    assert result["materials"][0]["tc_experimental_median_K"] == 12
    assert result["materials"][1]["candidate"] is False


def test_screening_rejects_duplicate_observations_and_nonfinite_values():
    t = [{"material_id": "a", "tc_theory_K": 10}]
    row = {"material_id": "a", "tc_K": 12, "source_arxiv_id": "s"}
    with pytest.raises(ValueError):
        screen(t, [row, row])
    with pytest.raises(ValueError):
        screen(t, [{**row, "tc_K": "nan"}])
