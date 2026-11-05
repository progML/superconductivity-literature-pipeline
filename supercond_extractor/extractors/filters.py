"""Apply thematic exclusions near the document beginning and detect explicit pressure conditions. These scope filters are separate from internal Tc candidate filters.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re

PRESSURE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:gpa|kbar|bar)\b", re.I)

FORBIDDEN_KEYWORDS = [
    "qubit",
    "josephson",
    "transmon",
    "fluxon",
    "squid",
    "majorana",
    "diode",
    "duality",
    "ads-cft",
]


def first_page_contains_forbidden(text: str) -> bool:
    first_page = text.split("\n\n", 1)[0].lower()
    return any(word in first_page for word in FORBIDDEN_KEYWORDS)


def contains_pressure(text: str) -> bool:
    return bool(PRESSURE_RE.search(text))
