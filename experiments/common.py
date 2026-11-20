"""Strict input contracts, hashes, and atomic experiment metadata."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
from collections import Counter
from pathlib import Path
import re
import subprocess
import unicodedata
from typing import Any

QUESTION_TYPES = {"tc_lookup": 33, "material_property": 20, "source_grounding": 18,
                  "threshold_group": 14, "comparison": 10, "open_evidence": 5}


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path}:{number}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected an object at {path}:{number}")
            rows.append(item)
    return rows


def write_json(path: Path, value: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, row: dict):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(canonical_json(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def nonempty(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def finite(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def require_unique(rows, field):
    values = [nonempty(r.get(field), field) for r in rows]
    if not values or len(set(values)) != len(values):
        raise ValueError(f"Nonempty unique {field} values are required")


def check_size(rows, expected, fixture):
    if not fixture and len(rows) != expected:
        raise ValueError(f"Expected {expected} real records, received {len(rows)}. --allow-small-fixture is for software fixtures only.")
    if not rows:
        raise ValueError("An empty dataset is not an experiment")


def load_questions(path, fixture=False):
    rows = read_jsonl(path)
    check_size(rows, 100, fixture)
    require_unique(rows, "question_id")
    for q in rows:
        nonempty(q.get("question"), "question")
        nonempty(q.get("reference_answer"), "reference_answer")
        if q.get("question_type") not in QUESTION_TYPES:
            raise ValueError("question_type must be one of the six documented benchmark types")
        sources = q.get("supporting_arxiv_ids")
        spans = q.get("evidence_spans")
        if not isinstance(sources, list) or not sources:
            raise ValueError("Each question needs a nonempty, unique supporting_arxiv_ids list")
        for source in sources:
            nonempty(source, "supporting_arxiv_id")
        if len(set(sources)) != len(sources):
            raise ValueError("supporting_arxiv_ids must be unique")
        if not isinstance(spans, list) or not 1 <= len(spans) <= 3:
            raise ValueError("Each question requires one to three evidence spans")
        for span in spans:
            if not isinstance(span, dict):
                raise ValueError("Evidence spans must be objects")
            nonempty(span.get("text"), "evidence text")
            if span.get("arxiv_id") not in sources:
                raise ValueError("Every evidence span must belong to a supporting source")
    if not fixture and Counter(q["question_type"] for q in rows) != QUESTION_TYPES:
        raise ValueError("The article's 100-question benchmark requires question-type counts 33/20/18/14/10/5")
    return rows


def formula_key(value):
    """Normalize typography only; preserve case, stoichiometry and doping signs."""
    value = html.unescape(unicodedata.normalize("NFKC", str(value)))
    value = re.sub(r"</?(?:sub|sup)>", "", value, flags=re.I)
    value = value.replace("−", "-")
    return re.sub(r"[\s${}_]", "", value)


def load_gold(path, fixture=False):
    rows = read_jsonl(path)
    check_size(rows, 59, fixture)
    require_unique(rows, "record_id")
    for row in rows:
        nonempty(row.get("arxiv_id"), "arxiv_id")
        nonempty(row.get("material_gold"), "material_gold")
        if "tc_gold" not in row:
            raise ValueError("tc_gold must be explicitly annotated as a number or null")
        tc = row.get("tc_gold")
        if tc is not None and finite(tc, "tc_gold") < 0:
            raise ValueError("Gold Tc must be nonnegative or null")
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError("aliases must be a list of expert-approved equivalents")
        for alias in aliases:
            nonempty(alias, "alias")
        for flag in ("primary_positive", "hard_case"):
            if flag in row and type(row[flag]) is not bool:
                raise ValueError(f"{flag} must be boolean")
        if not fixture and "primary_positive" not in row:
            raise ValueError("Real gold records require explicit primary_positive membership")
        if row.get("primary_positive") and tc is None:
            raise ValueError("A primary positive record requires a confirmed experimental Tc")
        if row.get("text_path") and row.get("pdf_path"):
            raise ValueError("Specify text_path or pdf_path, not both")
        for field in ("text_path", "pdf_path"):
            if field in row:
                nonempty(row[field], field)
    if not fixture and (sum(r["tc_gold"] is not None for r in rows) != 46 or sum(r["primary_positive"] for r in rows) != 33):
        raise ValueError("The article's gold59 requires 46 confirmed Tc values and 33 explicitly designated primary positives")
    return rows


def source_state():
    root = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    # File hashes also identify uncommitted code and source archives without .git.
    relevant = sorted([*Path(__file__).parent.glob("*.py"), *(root / "supercond_extractor").rglob("*.py"), root / "tools/score_qa.py"])
    hashes = {str(p.relative_to(root)): digest_file(p) for p in relevant if p.is_file()}
    return {"git_head": head, "source_sha256": object_digest(hashes), "files": hashes}


def prepare_run(output: Path, identity: dict, resume=False):
    output = Path(output)
    manifest = output / "manifest.json"
    run_id = object_digest(identity)
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if not resume or previous.get("experiment_id") != run_id:
            raise ValueError("Output exists or experiment inputs/config/source changed. Use a new directory; --resume requires the exact same identity.")
        return run_id
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be empty for a new experiment")
    output.mkdir(parents=True, exist_ok=True)
    write_json(manifest, {"experiment_id": run_id, "identity": identity, "status": "running", "historical_tables_reproduced": False})
    return run_id
