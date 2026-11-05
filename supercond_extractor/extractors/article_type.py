"""Classify article type from textual experimental and theoretical cues.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re

EXPERIMENT_RE = re.compile(
    r"""
    \b(
        experiment|experimental|
        measure(d|ments)?|observ(ed|ations)?|
        transport\s+measurement|
        arpes|stm|spectroscopy|
        thin\s+film|film\s+grown|
        sample|synthes(i|e)zed
    )\b
    """,
    re.I | re.X,
)
THEORY_RE = re.compile(
    r"""
    \b(
        theory|theoretical|
        model(ing)?|
        calculation(s)?|calculated|
        dft|ab\s+initio|first[-\s]?principles|
        mean[-\s]?field|
        simulation|
        hamiltonian
    )\b
    """,
    re.I | re.X,
)


def extract_article_type(text: str) -> str:
    has_exp = bool(EXPERIMENT_RE.search(text))
    has_theory = bool(THEORY_RE.search(text))
    if has_exp and has_theory:
        return "hybrid"
    if has_exp:
        return "experiment"
    if has_theory:
        return "theory"
    return ""
