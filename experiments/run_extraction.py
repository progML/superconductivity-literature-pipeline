"""Run the full domain extractor and a declared regex baseline on one gold set.

Gold annotations are never fed to either extractor. Existing gold.link_ok is
not reused to judge fresh predictions: linkage judgments bind to each new
prediction hash. The default gold set has exactly 59 material records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re

from experiments import PROTOCOL_VERSION
from experiments.common import append_jsonl, digest_file, load_gold, object_digest, prepare_run, read_jsonl, source_state, write_json
from supercond_extractor.extractors.filters import contains_pressure, first_page_contains_forbidden
from supercond_extractor.extractors.material import CHEM_ELEMENTS
from supercond_extractor.normalize import normalize_payload
from supercond_extractor.pdf.pdf_parse_errors import convert_pdf_to_text_with_error_capture
from supercond_extractor.pipeline import extract_payload


FORMULA = re.compile(r"(?<![A-Za-z])(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?){2,}(?![A-Za-z])")
ELEMENT = re.compile(r"([A-Z][a-z]?)(?:\d+(?:\.\d+)?)?")
TEMPERATURE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:K|kelvin)\b", re.I)
DIRECT_TC = re.compile(r"\bT\s*_?\s*c\s*(?:=|~|≈|:|is|of)?\s*(\d+(?:\.\d+)?)\s*(?:K|kelvin)\b", re.I)


def _sentence(text, start, end):
    left = max(text.rfind("\n", 0, start), text.rfind(". ", 0, start))
    right = text.find(". ", end)
    return text[left + 1:right + 1 if right >= 0 else min(len(text), end + 160)].strip()


def regex_extract(text):
    # Deliberately no primary-object ranking, material/Tc binding, article-type
    # classification, thematic exclusions, pressure checks or negative context.
    plain = re.sub(r"</?(?:sub|sup)>", "", text, flags=re.I)
    formulas = []
    for match in FORMULA.finditer(plain):
        formula = match.group()
        elements = ELEMENT.findall(formula)
        if len(elements) >= 2 and all(e in CHEM_ELEMENTS for e in elements):
            formulas.append(formula)
    chosen = (DIRECT_TC.search(plain) or TEMPERATURE.search(plain))
    return {"material": formulas[:1], "tc_K": float(chosen.group(1)) if chosen else None,
            "tc_evidence": _sentence(plain, chosen.start(), chosen.end()) if chosen else None}


def asset_path(record, gold_path, documents_dir=None):
    explicit = record.get("text_path") or record.get("pdf_path")
    if explicit:
        path = Path(explicit)
        path = path if path.is_absolute() else Path(gold_path).parent / path
        if not path.is_file():
            raise ValueError(f"Missing source asset for record {record['record_id']}: {path}")
        return path
    if documents_dir is None:
        raise ValueError("Each gold record needs text_path/pdf_path or --documents-dir")
    basename = record["arxiv_id"].replace("/", "_")
    choices = [Path(documents_dir) / (basename + suffix) for suffix in (".txt", ".pdf")]
    existing = [p for p in choices if p.is_file()]
    if len(existing) != 1:
        raise ValueError(f"Expected exactly one .txt or .pdf source for {record['record_id']}; provide an explicit path if both exist")
    return existing[0]


def run(gold_path, output, *, documents_dir=None, fixture=False, resume=False):
    gold_path, output = Path(gold_path), Path(output)
    gold = load_gold(gold_path, fixture)
    assets = {r["record_id"]: asset_path(r, gold_path, documents_dir) for r in gold}
    hashes = {key: digest_file(path) for key, path in assets.items()}
    identity = {"protocol": PROTOCOL_VERSION, "implementation": "newly_implemented_not_historical_runs",
                "dataset_kind": "software_fixture" if fixture else "author_provided_gold",
                "gold_sha256": digest_file(gold_path), "source_assets": hashes,
                "gold_counts": {"n_materials": len(gold), "n_confirmed_tc": sum(r["tc_gold"] is not None for r in gold),
                                "n_primary_positive": sum(r.get("primary_positive", False) for r in gold),
                                "n_hard_cases": sum(r.get("hard_case", False) for r in gold)},
                "systems": ["full", "regex"], "source": source_state(),
                "python": platform.python_version(),
                "regex_definition": "first formula with >=2 valid element tokens; first explicit Tc+K else first K value; no context validation"}
    experiment_id = prepare_run(output, identity, resume)
    ledger = output / "predictions.jsonl"
    completed = {}
    valid_keys = {(s, row["record_id"]) for row in gold for s in ("full", "regex")}
    for p in read_jsonl(ledger) if ledger.exists() else []:
        key = (p.get("system"), p.get("record_id"))
        if key not in valid_keys or key in completed or p.get("experiment_id") != experiment_id:
            raise ValueError("Existing predictions contain duplicate/unknown/foreign records")
        if p.get("output_sha256") != object_digest({k: v for k, v in p.items() if k != "output_sha256"}):
            raise ValueError("A saved prediction was edited; resume is not permitted")
        completed[key] = p
    text_cache = {}
    for record in gold:
        key = record["record_id"]
        if all((system, key) in completed for system in ("full", "regex")):
            continue
        path, sha = assets[key], hashes[key]
        if sha not in text_cache:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("Source asset changed during the run")
            text, warnings = convert_pdf_to_text_with_error_capture(raw) if path.suffix.lower() == ".pdf" else (raw.decode("utf-8"), [])
            if not text.strip():
                raise ValueError(f"Empty extracted text for {key}")
            text_cache[sha] = (text, warnings)
        text, warnings = text_cache[sha]
        excluded = "filtered_firstPage" if first_page_contains_forbidden(text) else "filtered_pressure" if contains_pressure(text) else None
        for system in ("full", "regex"):
            if (system, key) in completed:
                continue
            if system == "full":
                payload = normalize_payload(extract_payload(text)) if excluded is None else {"material": [], "tc_K": None, "tc_evidence": None}
                status = excluded or payload.get("material_status", "unknown")
            else:
                payload, status = regex_extract(text), "regex_baseline"
            prediction = {"prediction_id": object_digest({"experiment": experiment_id, "system": system, "record": key}),
                          "experiment_id": experiment_id, "record_id": key, "arxiv_id": record["arxiv_id"],
                          "system": system, "input_sha256": sha, "status": status, "payload": payload,
                          "material": payload.get("material", []), "tc_K": payload.get("tc_K"),
                          "tc_evidence": payload.get("tc_evidence"), "pdf_warnings": warnings, "link_ok": None}
            prediction["output_sha256"] = object_digest(prediction)
            append_jsonl(ledger, prediction)
            completed[(system, key)] = prediction
    manifest = json.loads((output / "manifest.json").read_text())
    manifest.update(status="complete", completed_records=len(completed), expected_records=len(valid_keys))
    write_json(output / "manifest.json", manifest)
    return list(completed.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--documents-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-small-fixture", action="store_true")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    rows = run(a.gold, a.output, documents_dir=a.documents_dir, fixture=a.allow_small_fixture, resume=a.resume)
    print(f"Saved {len(rows)} predictions; per-prediction linkage judgments may still be required.")


if __name__ == "__main__":
    main()
