"""Normalize extracted payload structure and remove control characters rejected by PostgreSQL JSONB. Numerical extraction rules remain in extractors/.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from typing import Any, Mapping

from .models import SupercondPayload

import re

_JSONB_FORBIDDEN_CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def clean_jsonb_text(value: str) -> str:
    """Удаляет управляющие символы, которые PostgreSQL jsonb не принимает."""

    value = _JSONB_FORBIDDEN_CONTROL_RE.sub(" ", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def clean_jsonb_value(value):
    """Рекурсивно чистит строки внутри dict/list перед записью в jsonb."""

    if isinstance(value, str):
        return clean_jsonb_text(value)

    if isinstance(value, list):
        return [clean_jsonb_value(item) for item in value]

    if isinstance(value, dict):
        return {
            key: clean_jsonb_value(item)
            for key, item in value.items()
        }

    return value

def normalize_payload(payload: Mapping[str, Any]) -> SupercondPayload:
    """Приводит результат экстракторов к стабильной структуре JSONB

    Экстракторы могут вернуть неполные данные или значения не того типа.
    Эта функция гарантирует, что перед записью в БД payload всегда имеет
    одинаковый набор полей и ожидаемые типы значений.
    """

    material = payload.get("material")
    if not isinstance(material, list):
        material = []

    material_status = payload.get("material_status")
    if not material_status:
        material_status = "done" if material else "material_not_found"

    debye_frequency = payload.get("debye_frequency") or []
    if not isinstance(debye_frequency, list):
        debye_frequency = [debye_frequency]

    # return {
    #     "tc_K": payload.get("tc_K"),
    #     "type": payload.get("type"),
    #     "material": material,
    #     "dimensionality": payload.get("dimensionality"),
    #     "unconventional": payload.get("unconventional"),
    #     "debye_frequency": debye_frequency,
    #     "material_status": str(material_status),
    #     # Диагностические поля: показывают, из какого предложения выбран Tc.
    #     # Они не участвуют в статусах, но помогают находить ложные температуры.
    #     "tc_evidence": payload.get("tc_evidence"),
    #     "tc_evidence_context": payload.get("tc_evidence_context"),
    #     "tc_evidence_kind": payload.get("tc_evidence_kind"),
    #     "tc_evidence_score": payload.get("tc_evidence_score"),
    # }
    normalized = {
        "tc_K": payload.get("tc_K"),
        "type": payload.get("type"),
        "material": material,
        "dimensionality": payload.get("dimensionality"),
        "unconventional": payload.get("unconventional"),
        "debye_frequency": debye_frequency,
        "material_status": str(material_status),
        "tc_evidence": payload.get("tc_evidence"),
        "tc_evidence_context": payload.get("tc_evidence_context"),
        "tc_evidence_kind": payload.get("tc_evidence_kind"),
        "tc_evidence_score": payload.get("tc_evidence_score"),
    }

    return clean_jsonb_value(normalized)


def payload_status(payload: Mapping[str, Any]) -> str:
    """Возвращает статус обработки статьи для таблицы arxiv_processing_status."""

    return str(
        payload.get("material_status")
        or ("done" if payload.get("material") else "material_not_found")
    )