"""Normalize chemical notation into plain and searchable material metadata.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re
from html import unescape
from typing import Any


_SUB_RE = re.compile(r"<\s*sub\s*>(.*?)<\s*/\s*sub\s*>", re.IGNORECASE | re.DOTALL)
_SUP_RE = re.compile(r"<\s*sup\s*>(.*?)<\s*/\s*sup\s*>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def strip_formula_html(value: str) -> str:
    """Переводит HTML-формулу в обычный текст для поиска и вывода.

    Пример:
        MgB<sub>2</sub> -> MgB2
        YBa<sub>2</sub>Cu<sub>3</sub>O<sub>6+x</sub> -> YBa2Cu3O6+x
    """

    value = unescape(value or "")
    value = _SUB_RE.sub(r"\1", value)
    value = _SUP_RE.sub(r"\1", value)
    value = _TAG_RE.sub("", value)
    return value.strip()


def normalize_material_for_search(value: str) -> str:
    """Нормализует материал до формы, удобной для сравнения с запросом.

    Нормализация намеренно простая: убираем HTML, пробелы, дефисы и часть
    пунктуации, приводим к нижнему регистру. Это позволяет сопоставлять
    пользовательский `MgB2` с сохраненным `MgB<sub>2</sub>`.
    """

    value = strip_formula_html(value).lower()
    value = value.replace("−", "-")
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[\-_{}()\[\],.;:/\\]", "", value)
    return value


def normalize_query_for_material_match(value: str) -> str:
    """Нормализует пользовательский запрос для поиска упоминаний материалов."""

    value = (value or "").lower()
    value = value.replace("−", "-")
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[\-_{}()\[\],.;:/\\]", "", value)
    return value


def build_material_search_metadata(materials: Any) -> tuple[list[str], list[str]]:
    """Возвращает material_plain и material_norm для списка материалов из payload."""

    if not isinstance(materials, list):
        return [], []

    material_plain: list[str] = []
    material_norm: list[str] = []

    for item in materials:
        if not isinstance(item, str):
            continue

        plain = strip_formula_html(item)
        norm = normalize_material_for_search(item)

        if plain and plain not in material_plain:
            material_plain.append(plain)
        if norm and norm not in material_norm:
            material_norm.append(norm)

    return material_plain, material_norm
