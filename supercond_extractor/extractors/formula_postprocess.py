"""Repair formula subscripts and use source context to restore damaged chemical notation.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re

_TAG_RE = re.compile(r"<[^>]+>")
_MINUS_MAP = str.maketrans({"−": "-", "–": "-", "—": "-"})
_RE123_RE = r"(?:Y|Ho|Er|Tm|Yb|Lu|Dy|Tb|Gd|Eu|Sm|Nd|Pr|La)"


def _plain_formula(s: str) -> str:
    """Возвращает компактную plain-text версию формулы."""

    if not s:
        return ""
    s = s.translate(_MINUS_MAP)
    s = _TAG_RE.sub("", s)
    s = re.sub(r"\s+", "", s)
    return s


def _html_sub_formula(formula: str) -> str:
    """Преобразует известные формулы купратов в HTML-формат проекта."""

    formula = formula.translate(_MINUS_MAP)

    m = re.fullmatch(r"(La)2-x(Sr)xCuO4", formula, re.I)
    if m:
        return f"{m.group(1)}<sub>2-x</sub>{m.group(2)}<sub>x</sub>CuO<sub>4</sub>"

    m = re.fullmatch(r"(Pr|Nd|Sm|Eu)2-x(Ce)xCuO4", formula, re.I)
    if m:
        return f"{m.group(1)}<sub>2-x</sub>{m.group(2)}<sub>x</sub>CuO<sub>4</sub>"

    m = re.fullmatch(rf"({_RE123_RE})Ba2Cu3O7(?:[-+]?δ)?(?:system)?", formula, re.I)
    if m and "δ" in formula:
        # RE-123 купраты обычно записываются как REBa2Cu3O7-δ.
        # PDF extraction иногда теряет минус или склеивает
        return f"{m.group(1)}Ba<sub>2</sub>Cu<sub>3</sub>O<sub>7-δ</sub>"

    return ""


def repair_formula_subscripts(formula: str) -> str:
    """
    Исправляет типовые ошибки нижних индексов в химической формуле.
    """

    if not formula:
        return formula

    formula = formula.translate(_MINUS_MAP)
    plain = _plain_formula(formula)

    repaired = _html_sub_formula(plain)
    if repaired:
        return repaired

    return formula


def repair_material_with_text_context(
    material: str,
    text: str,
    start: int | None = None,
    end: int | None = None,
) -> str:
    """
    Восстанавливает формулу материала по соседнему тексту.

    Используется для случаев, когда сам кандидат был извлечен укороченным,
    но рядом в исходном тексте остался потерянный суффикс.
    """

    material = repair_formula_subscripts(material)
    plain = _plain_formula(material)
    if not material or not text:
        return material

    m = re.fullmatch(rf"({_RE123_RE})Ba2Cu3O7", plain, re.I)
    if not m:
        return material

    if start is not None and end is not None:
        local = text[max(0, start - 8): min(len(text), end + 32)]
        haystack = _plain_formula(local)
    else:
        haystack = _plain_formula(text)

    if re.search(re.escape(plain) + r"-?δ(?:system)?", haystack, re.I):
        return f"{m.group(1)}Ba<sub>2</sub>Cu<sub>3</sub>O<sub>7-δ</sub>"

    return material
