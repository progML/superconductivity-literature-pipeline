"""Classify dimensionality from bulk and two-dimensional or thin-film text cues.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re

DIM_2D_RE = re.compile(
    r"\b(2d|two[-\s]?dimensional|single[-\s]?layer|monolayer|thin\s+film|ultrathin)\b",
    re.I,
)
BULK_RE = re.compile(r"\b(bulk|three[-\s]?dimensional|3d|single\s+crystal)\b", re.I)


def extract_dimensionality(text: str) -> str:
    has_2d = bool(DIM_2D_RE.search(text))
    has_bulk = bool(BULK_RE.search(text))

    if has_2d and has_bulk:
        return "mix of dimension"

    if has_2d:
        return "2D"

    return "Bulk"
