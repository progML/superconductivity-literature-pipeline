"""Infer material, temperature, dimensionality, paper-type, and unconventional-superconductivity constraints from a natural-language question.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re
from dataclasses import dataclass, field

from supercond_extractor.rag.materials import normalize_query_for_material_match


@dataclass(frozen=True)
class QueryFilters:
    """Фильтры, автоматически извлеченные из обычного пользовательского вопроса."""

    material_norm: str | None = None
    tc_min: float | None = None
    tc_max: float | None = None
    dimensionality: str | None = None
    unconventional: bool | None = None
    paper_type: str | None = None
    matched_terms: dict[str, str] = field(default_factory=dict)

    def has_filters(self) -> bool:
        return any(
            value is not None
            for value in (
                self.material_norm,
                self.tc_min,
                self.tc_max,
                self.dimensionality,
                self.unconventional,
                self.paper_type,
            )
        )


# Небольшой словарь популярных алиасов. Основной источник материалов все равно
# берется из уже проиндексированной БД через known_material_norms.
MATERIAL_ALIASES: dict[str, str] = {
    "mgb2": "mgb2",
    "magnesiumdiboride": "mgb2",
    "ybco": "ybco",
    "bscco": "bscco",
    "lsco": "lsco",
    "ncco": "ncco",
    "pcco": "pcco",
    "plcco": "plcco",
    "cuo2": "cuo2",
    "cecoin5": "cecoin5",
    "sr2ruo4": "sr2ruo4",
    "kos2o6": "kos2o6",
    "high-tccuprates": "hightccuprates",
    "hightccuprates": "hightccuprates",
    "cuprates": "hightccuprates",
    "купраты": "hightccuprates",
}


def _to_float(value: str) -> float:
    return float(value.replace(",", "."))


def _extract_material(question: str, known_material_norms: set[str] | None) -> tuple[str | None, str | None]:
    q_norm = normalize_query_for_material_match(question)

    # Сначала ищем по материалам, которые реально есть в индексе.
    # Сортировка по длине нужна, чтобы более длинные формулы выигрывали у коротких.
    if known_material_norms:
        for material in sorted(known_material_norms, key=len, reverse=True):
            if material and material in q_norm:
                return material, material

    # Затем fallback по ручным алиасам.
    for alias, material_norm in sorted(MATERIAL_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        alias_norm = normalize_query_for_material_match(alias)
        if alias_norm and alias_norm in q_norm:
            return material_norm, alias

    return None, None


def _extract_tc_range(question: str) -> tuple[float | None, float | None, str | None]:
    q = question.lower()

    # Выше 50 K / больше 50 K / above 50 K.
    m = re.search(r"(?:выше|больше|более|greater than|more than|above|over)\s+(\d+(?:[\.,]\d+)?)\s*(?:k|к|kelvin|кельвин)?", q)
    if m:
        return _to_float(m.group(1)), None, f">= {m.group(1)} K"

    # Ниже 20 K / меньше 20 K / below 20 K.
    m = re.search(r"(?:ниже|меньше|менее|less than|below|under)\s+(\d+(?:[\.,]\d+)?)\s*(?:k|к|kelvin|кельвин)?", q)
    if m:
        return None, _to_float(m.group(1)), f"<= {m.group(1)} K"

    # Около 40 K / примерно 40 K / around 40 K.
    m = re.search(r"(?:около|примерно|порядка|around|about|near)\s+(\d+(?:[\.,]\d+)?)\s*(?:k|к|kelvin|кельвин)?", q)
    if m:
        value = _to_float(m.group(1))
        delta = max(5.0, value * 0.15)
        return value - delta, value + delta, f"around {value:g} K"

    # Диапазон 35-45 K / 35–45 K.
    m = re.search(r"(\d+(?:[\.,]\d+)?)\s*[-–—]\s*(\d+(?:[\.,]\d+)?)\s*(?:k|к|kelvin|кельвин)", q)
    if m:
        left = _to_float(m.group(1))
        right = _to_float(m.group(2))
        return min(left, right), max(left, right), f"{left:g}-{right:g} K"

    return None, None, None


def parse_query_filters(question: str, known_material_norms: set[str] | None = None) -> QueryFilters:
    """Извлекает простые фильтры из обычного вопроса без дополнительных CLI-флагов."""

    q = question.lower()
    matched_terms: dict[str, str] = {}

    material_norm, material_term = _extract_material(question, known_material_norms)
    if material_norm:
        matched_terms["material"] = material_term or material_norm

    tc_min, tc_max, tc_term = _extract_tc_range(question)
    if tc_term:
        matched_terms["tc_K"] = tc_term

    dimensionality: str | None = None
    if any(term in q for term in ("2d", "2-d", "quasi-2d", "two-dimensional", "двумер")):
        dimensionality = "2D"
        matched_terms["dimensionality"] = "2D"
    elif any(term in q for term in ("bulk", "3d", "3-d", "объемн", "объёмн")):
        dimensionality = "Bulk"
        matched_terms["dimensionality"] = "Bulk"

    unconventional: bool | None = None
    if "unconventional" in q or "нетрадицион" in q or "нестандартн" in q:
        unconventional = True
        matched_terms["unconventional"] = "true"

    paper_type: str | None = None
    if "experiment" in q or "experimental" in q or "эксперимент" in q:
        paper_type = "experiment"
        matched_terms["type"] = "experiment"
    elif "theory" in q or "theoretical" in q or "теор" in q:
        paper_type = "theory"
        matched_terms["type"] = "theory"
    elif "hybrid" in q or "гибрид" in q:
        paper_type = "hybrid"
        matched_terms["type"] = "hybrid"

    return QueryFilters(
        material_norm=material_norm,
        tc_min=tc_min,
        tc_max=tc_max,
        dimensionality=dimensionality,
        unconventional=unconventional,
        paper_type=paper_type,
        matched_terms=matched_terms,
    )
