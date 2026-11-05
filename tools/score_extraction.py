"""Score expert-audited extraction predictions on a positive material subset.

New release support only. Alias equivalence and material-to-Tc linkage require
explicit expert judgments. No regex or ablation predictions are synthesized.
"""

import argparse
import json
import math
from pathlib import Path

from tools.score_qa import read_jsonl


def score(gold, predictions, tolerance_K=8.0):
    if not math.isfinite(tolerance_K) or tolerance_K < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    expected = {g["record_id"]: g for g in gold}
    if not expected or len(expected) != len(gold):
        raise ValueError("Gold must be nonempty with unique record_id values")
    for g in gold:
        if g["tc_gold"] is None or not math.isfinite(float(g["tc_gold"])):
            raise ValueError("This scorer requires a positive subset with finite Tc gold values")
    grouped = {}
    for p in predictions:
        system = p["system"]
        rows = grouped.setdefault(system, {})
        key = p["record_id"]
        if key not in expected or key in rows:
            raise ValueError("Prediction has an unknown or duplicate record_id")
        for flag in ("material_ok", "link_ok"):
            if type(p[flag]) is not bool:
                raise ValueError(f"{flag} requires a boolean expert judgment")
        if p.get("tc_K") is not None and not math.isfinite(float(p["tc_K"])):
            raise ValueError("Predicted Tc must be finite or null")
        rows[key] = p
    if not grouped:
        raise ValueError("No predictions")
    result = {"metric_contract": "portable-positive-subset-v1; expert judgments required", "tolerance_K": tolerance_K, "systems": {}}
    for system, rows in grouped.items():
        if set(rows) != set(expected):
            raise ValueError(f"Incomplete gold coverage for {system}")
        detail = []
        for key, p in rows.items():
            tc_ok = p["tc_K"] is not None and abs(float(p["tc_K"]) - float(expected[key]["tc_gold"])) <= tolerance_K
            detail.append({"record_id": key, "material_ok": p["material_ok"], "tc_ok": tc_ok,
                           "pair_ok": tc_ok and p["material_ok"] and p["link_ok"]})
        n = len(detail)
        result["systems"][system] = {"n": n, "material_accuracy": sum(x["material_ok"] for x in detail) / n,
                                      "tc_accuracy": sum(x["tc_ok"] for x in detail) / n,
                                      "pair_accuracy": sum(x["pair_ok"] for x in detail) / n, "records": detail}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--tolerance-k", type=float, default=8.0)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    result = score(read_jsonl(a.gold), read_jsonl(a.predictions), a.tolerance_k)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
