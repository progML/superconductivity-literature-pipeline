"""Define the typed JSONB payload contract shared by extraction and storage.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from typing import Any, TypedDict


class SupercondPayload(TypedDict):
    """Итоговая структура payload, которая записывается в arxiv_paper.payload."""

    tc_K: float | None
    type: str | None
    material: list[str]
    dimensionality: str | None
    unconventional: bool | None
    debye_frequency: list[Any]
    material_status: str
    tc_evidence: str | None
    tc_evidence_context: str | None
    tc_evidence_kind: str | None
    tc_evidence_score: float | None
