"""Detect textual cues of unconventional superconductivity; a cue is not a physical confirmation.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re

UNCONVENTIONAL_RE = re.compile(r"\b(antiferromagnet|mott\s+insulator)\b", re.I)


def extract_unconventional(text: str) -> bool:
    return bool(UNCONVENTIONAL_RE.search(text))
