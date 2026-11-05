"""Compare expert-aligned theoretical values with median experimental Tc.

Added release utility implementing the manuscript's stated median comparison.
It does not perform expert alignment, claim to recreate the missing 200-row
study, or identify unconventional superconductivity.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def positive_number(raw):
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Tc must be finite and nonnegative")
    return value


def screen(theory, experiment):
    theories = {}
    for row in theory:
        key = row["material_id"].strip()
        if not key or key in theories:
            raise ValueError("Theoretical material_id must be nonempty and unique")
        theories[key] = positive_number(row["tc_theory_K"])
    observations = defaultdict(list)
    seen = set()
    for row in experiment:
        key = row["material_id"].strip()
        source = row["source_arxiv_id"].strip()
        if not key or not source:
            raise ValueError("Every observation needs an aligned material and source")
        value = positive_number(row["tc_K"])
        dedupe_key = (key, source, value)
        if dedupe_key in seen:
            raise ValueError("Duplicate experimental observation; curate it explicitly")
        seen.add(dedupe_key)
        observations[key].append((value, source))
    if not theories or not observations:
        raise ValueError("Both input tables must be nonempty")
    matches = []
    for key in sorted(theories.keys() & observations.keys()):
        values = observations[key]
        med = median(v for v, _ in values)
        matches.append({"material_id": key, "tc_theory_K": theories[key], "tc_experimental_median_K": med,
                        "n_observations": len(values), "source_arxiv_ids": sorted({s for _, s in values}),
                        "candidate": med > theories[key]})
    return {"method": "median(experiment) > theory; expert alignment required",
            "n_matched": len(matches), "n_candidates": sum(m["candidate"] for m in matches),
            "unmatched_theory": sorted(theories.keys() - observations.keys()),
            "unmatched_experiment": sorted(observations.keys() - theories.keys()), "materials": matches}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--theory", type=Path, required=True)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    with a.theory.open(newline="", encoding="utf-8") as f:
        theory = list(csv.DictReader(f))
    with a.experiment.open(newline="", encoding="utf-8") as f:
        experiment = list(csv.DictReader(f))
    result = screen(theory, experiment)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
