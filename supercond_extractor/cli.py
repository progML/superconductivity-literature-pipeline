"""Local extraction without a database, object store, or embedding model.

Added for artifact inspection. This entry point calls the supplied extraction
pipeline; it is not the missing historical gold-set experiment runner.
"""

import argparse
import hashlib
import json
from pathlib import Path

from . import __version__
from .extractors.filters import contains_pressure, first_page_contains_forbidden
from .normalize import normalize_payload
from .pipeline import extract_payload


def extract_local(path: Path, apply_scope_filters: bool = True) -> dict:
    data = path.read_bytes()
    warnings = []
    if path.suffix.lower() == ".pdf":
        from .pdf.pdf_parse_errors import convert_pdf_to_text_with_error_capture

        text, warnings = convert_pdf_to_text_with_error_capture(data)
    else:
        text = data.decode("utf-8")
    exclusion = None
    if apply_scope_filters:
        if first_page_contains_forbidden(text):
            exclusion = "filtered_firstPage"
        elif contains_pressure(text):
            exclusion = "filtered_pressure"
    payload = normalize_payload(extract_payload(text)) if exclusion is None else None
    return {
        "software_version": __version__,
        "input": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "scope_filters_applied": apply_scope_filters,
        "status": exclusion or (payload or {}).get("material_status", "unknown"),
        "payload": payload,
        "pdf_warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="UTF-8 text or PDF files")
    parser.add_argument("--output", type=Path, help="Output JSONL; otherwise stdout")
    parser.add_argument("--skip-scope-filters", action="store_true", help="Skip only document-scope exclusions; this is NOT the paper's no-filter ablation")
    args = parser.parse_args()
    # Fail on a missing input instead of writing a misleading successful record.
    lines = [json.dumps(extract_local(p, not args.skip_scope_filters), ensure_ascii=False, allow_nan=False) for p in args.inputs]
    result = "\n".join(lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
