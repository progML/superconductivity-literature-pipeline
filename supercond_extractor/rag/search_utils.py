"""Score text quality, formula or bibliography noise, material and Tc evidence, and source diversity after vector retrieval.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence


SearchRow = tuple[str, int, str, dict, float]


# Если score выше этого порога, chunk почти наверняка вреден для RAG-контекста:
# список литературы, плотная подпись к рисунку, таблица или набор формул.
# Одиночное упоминание Fig./Table не удаляет нормальный абзац.
_UNUSABLE_NOISE_SCORE = 2.2


# Весовые коэффициенты итогового reranking. Они намеренно собраны в одном месте,
# чтобы не размазывать логику ранжирования по search.py.
_MATERIAL_MISSING_PENALTY = 0.08
_TC_MISSING_PENALTY = 0.10
_TC_WEAK_BONUS = 0.04
_TC_STRONG_BONUS = 0.12
_NOISE_WEIGHT = 0.025


_REFERENCE_MARKERS = re.compile(
    r"(?i)("
    r"phys\.\s*rev|physical\s+review|rev\.\s*mod\.\s*phys|"
    r"physica\s*c|nature|science|"
    r"j\.\s*[a-z]|journal|solid\s+state|"
    r"supercond\.\s*sci\.\s*technol|jetp|"
    r"proc\.\s+natl|proceedings|"
    r"arxiv|preprint|doi|"
    r"et\s+al\."
    r")"
)


_REF_HEADING = re.compile(r"(?i)(^|\s)(references|bibliography)\s*[:\.]?")


_FIGURE_TABLE_MARKERS = re.compile(
    r"(?i)("
    r"\bfig(?:ure)?\.?\s*\d|"
    r"\btable\s*\d|"
    r"\binset\b|"
    r"\bcolor\s+online\b|"
    r"\barbitrary\s+units\b|"
    r"\bintensity\b|"
    r"\bsemilogarithmic\s+plot\b|"
    r"\bx-ray\s+diffraction\b|"
    r"\bscaling\s+attempt\b|"
    r"\bxanes\b|"
    r"\bxmcd\b|"
    r"\bxnld\b|"
    r"\bbragg\s+vector\b|"
    r"\benergy\s*\(\s*kev\s*\)"
    r")"
)


_FORMULA_MARKERS = re.compile(
    r"(?i)("
    r"\beq\.?\s*\(?\d+\)?|"
    r"\b[a-z]\s*\([^)]*\)\s*=|"
    r"∝|≈|≃|≥|≤|√|∆|ν|ρ|µ|φ|π|σ|"
    r"\|[^|]{0,20}\||"
    r"\^\{?[-+]?\d|"
    r"<sup>|<sub>"
    r")"
)


_TC_MARKERS = re.compile(
    r"(?i)("
    r"t\s*<sub>\s*c\s*</sub>|"
    r"\bt\s*_?\s*c\b|"
    r"\btc\b|"
    r"critical\s+temperatures?|"
    r"transition\s+temperatures?|"
    r"superconducting\s+transition\s+temperatures?|"
    r"resistive\s+transitions?"
    r")"
)


_KELVIN_VALUE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*K\b")


@dataclass(frozen=True)
class RankedChunk:
    """Внутреннее представление chunk-а на этапе reranking."""

    row: SearchRow
    noise_score: float
    material_evidence: bool
    tc_evidence_score: int
    rank_score: float

    @property
    def arxiv_id(self) -> str:
        return self.row[0]



def _compact_text(text: str) -> str:
    return " ".join((text or "").split())



def _letters_ratio(text: str) -> float:
    return sum(ch.isalpha() for ch in text) / max(len(text), 1)



def _digits_ratio(text: str) -> float:
    return sum(ch.isdigit() for ch in text) / max(len(text), 1)



def _punct_math_ratio(text: str) -> float:
    math_chars = "=+-−*/^_<>|()[]{}.,;:µνρπσ∆√≈≃≤≥∝"
    return sum(ch in math_chars for ch in text) / max(len(text), 1)



def _normalize_for_evidence(text: str) -> str:
    """Нормализует текст для поиска явного материала внутри chunk-а."""

    value = text.lower()
    value = re.sub(r"<\s*/?\s*(sub|sup)\s*>", "", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = value.replace("−", "-").replace("–", "-")
    value = re.sub(r"[\s_\-{}()\[\],.;:]+", "", value)
    return value



def has_material_evidence(text: str, material_norm: str | None) -> bool:
    """Проверяет, есть ли материал из запроса в самом тексте chunk-а."""

    if not text or not material_norm:
        return False

    normalized_text = _normalize_for_evidence(text)
    normalized_material = _normalize_for_evidence(material_norm)
    if not normalized_material:
        return False

    return normalized_material in normalized_text



def _tc_evidence_score(text: str) -> int:
    """Возвращает силу Tc evidence.

    0 — Tc-контекста нет.
    1 — есть общий маркер Tc/transition temperature.
    2 — есть сильное evidence: Tc/critical/transition рядом со значением в K.
    """

    if not text:
        return 0

    compact = _compact_text(text)
    if not _TC_MARKERS.search(compact):
        return 0

    # Сильное evidence: маркер Tc и значение в Кельвинах находятся рядом.
    near_tc_value_patterns = (
        r"(?i)(?:t\s*<sub>\s*c\s*</sub>|\btc\b|critical\s+temperature|transition\s+temperature|superconducting\s+transition).{0,140}\b\d+(?:\.\d+)?\s*K\b",
        r"(?i)\b\d+(?:\.\d+)?\s*K\b.{0,140}(?:t\s*<sub>\s*c\s*</sub>|\btc\b|critical\s+temperature|transition\s+temperature|superconducting\s+transition)",
    )
    if any(re.search(pattern, compact) for pattern in near_tc_value_patterns):
        return 2

    # Если в chunk-е есть Tc-маркер и вообще есть значение в K, это слабее, но
    # все равно полезнее для вопроса про критическую температуру, чем абзац без Tc.
    if _KELVIN_VALUE.search(compact):
        return 1

    return 1



def has_tc_evidence(text: str) -> bool:
    """Совместимый helper: True, если chunk содержит любой Tc-контекст."""

    return _tc_evidence_score(text) > 0



def is_reference_chunk(text: str) -> bool:
    """Определяет chunks, которые почти целиком являются списком литературы."""

    if not text:
        return False

    compact = _compact_text(text)
    if len(compact) < 200:
        return False

    head = compact[:500]
    has_ref_heading = bool(_REF_HEADING.search(head))
    bracket_refs = len(re.findall(r"\[\s*\d{1,3}\s*\]", compact))
    glued_number_refs = len(
        re.findall(r"(?:^|\s)\d{1,3}\s*\.?\s*[A-Z][A-Za-zА-Яа-я\-\.]{1,}", compact)
    )
    marker_hits = len(_REFERENCE_MARKERS.findall(compact))
    year_hits = len(re.findall(r"\b(?:19|20)\d{2}\b", compact))

    if has_ref_heading and (bracket_refs >= 2 or glued_number_refs >= 3 or marker_hits >= 2):
        return True
    if bracket_refs >= 4 and (marker_hits >= 2 or year_hits >= 3):
        return True
    if glued_number_refs >= 5 and marker_hits >= 3 and year_hits >= 3:
        return True
    if marker_hits >= 7 and year_hits >= 4:
        return True

    return False



def is_bad_chunk(text: str) -> bool:
    """Отсекает явно испорченные PDF chunks."""

    if not text or len(text.strip()) < 200:
        return True

    if re.search(r"([A-Za-z])\1{7,}", text):
        return True

    repeated_runs = re.findall(r"([A-Za-z])\1{4,}", text)
    if len(repeated_runs) >= 3:
        return True

    if _letters_ratio(text) < 0.30:
        return True

    return False



def calculate_chunk_noise_score(text: str) -> float:
    """Считает уровень шума chunk-а.

    Score используется двумя способами: очень шумные chunks удаляются, умеренно
    шумные остаются, но получают штраф в итоговом ранжировании. Это позволяет не
    терять полезные абзацы с одиночной ссылкой на рисунок, но убирать плотные
    блоки вида FIG/Table/оси/формулы/числовые массивы.
    """

    if not text or len(text.strip()) < 200:
        return 3.0

    compact = _compact_text(text)
    score = 0.0

    if is_bad_chunk(compact):
        score += 2.7

    if is_reference_chunk(compact):
        score += 2.7

    figure_hits = len(_FIGURE_TABLE_MARKERS.findall(compact))
    formula_hits = len(_FORMULA_MARKERS.findall(compact))
    digits_ratio = _digits_ratio(compact)
    math_ratio = _punct_math_ratio(compact)
    letters_ratio = _letters_ratio(compact)
    html_formula_tags = len(re.findall(r"(?i)<(?:sub|sup)>", compact))
    numeric_runs = len(re.findall(r"(?:\b\d+(?:\.\d+)?\b[\s,;:/\-–—]*){6,}", compact))
    axis_like_tokens = len(
        re.findall(
            r"(?i)\b(?:x|y|t|k|h|j|e|d|cm|nm|ev|mev|ka|ma|tesla|field|energy|intensity|current|voltage)\b",
            compact,
        )
    )

    score += min(1.2, figure_hits * 0.30)
    score += min(0.9, formula_hits * 0.035)
    score += min(0.7, html_formula_tags * 0.020)

    if digits_ratio > 0.08:
        score += min(1.0, (digits_ratio - 0.08) * 5.0)
    if math_ratio > 0.10:
        score += min(1.0, (math_ratio - 0.10) * 4.0)
    if letters_ratio < 0.55:
        score += min(0.8, (0.55 - letters_ratio) * 2.0)

    # Жесткие комбинации: один маркер Figure еще не проблема, но Figure +
    # плотные числа/формулы/оси почти всегда означает подпись к графику или
    # склеенный табличный блок, который вреден для LLM-контекста.
    if figure_hits >= 2 and (digits_ratio >= 0.09 or math_ratio >= 0.11):
        score += 1.2
    if figure_hits >= 1 and numeric_runs >= 1:
        score += 1.0
    if figure_hits >= 1 and axis_like_tokens >= 10 and digits_ratio >= 0.07:
        score += 1.0
    if formula_hits >= 14 and math_ratio >= 0.13 and letters_ratio < 0.62:
        score += 1.1
    if numeric_runs >= 2 and (math_ratio >= 0.10 or axis_like_tokens >= 10):
        score += 1.0

    return score



def is_figure_or_formula_noise_chunk(text: str) -> bool:
    """True, если chunk похож на рисунок, таблицу или формульный блок."""

    return calculate_chunk_noise_score(text) >= _UNUSABLE_NOISE_SCORE



def is_unusable_chunk(text: str) -> bool:
    """Единая проверка chunk-а перед выдачей и передачей в LLM."""

    return calculate_chunk_noise_score(text) >= _UNUSABLE_NOISE_SCORE



def _calculate_rank_score(
    item: RankedChunk,
    *,
    material_norm: str | None,
    prefer_tc_evidence: bool,
) -> float:
    """Считает итоговый score reranking.

    Меньше score — выше chunk. За основу берется исходная cosine distance,
    затем добавляются штрафы за шум и отсутствие evidence, а сильное Tc evidence
    получает заметный бонус, если вопрос действительно про критическую температуру.
    """

    score = item.row[4]

    if material_norm and not item.material_evidence:
        score += _MATERIAL_MISSING_PENALTY

    if prefer_tc_evidence:
        if item.tc_evidence_score >= 2:
            score -= _TC_STRONG_BONUS
        elif item.tc_evidence_score == 1:
            score -= _TC_WEAK_BONUS
        else:
            score += _TC_MISSING_PENALTY

    score += item.noise_score * _NOISE_WEIGHT
    return score



def _make_ranked_chunk(
    row: SearchRow,
    *,
    material_norm: str | None,
    prefer_tc_evidence: bool,
) -> RankedChunk | None:
    text = row[2]
    noise_score = calculate_chunk_noise_score(text)
    if noise_score >= _UNUSABLE_NOISE_SCORE:
        return None

    material_evidence = has_material_evidence(text, material_norm)
    tc_evidence_score = _tc_evidence_score(text)
    temp_item = RankedChunk(
        row=row,
        noise_score=noise_score,
        material_evidence=material_evidence,
        tc_evidence_score=tc_evidence_score,
        rank_score=0.0,
    )
    rank_score = _calculate_rank_score(
        temp_item,
        material_norm=material_norm,
        prefer_tc_evidence=prefer_tc_evidence,
    )
    return RankedChunk(
        row=row,
        noise_score=noise_score,
        material_evidence=material_evidence,
        tc_evidence_score=tc_evidence_score,
        rank_score=rank_score,
    )



def rerank_rows(
    rows: Sequence[SearchRow],
    *,
    top_k: int,
    max_chunks_per_paper: int = 2,
    material_norm: str | None = None,
    prefer_tc_evidence: bool = False,
) -> list[SearchRow]:
    """Фильтрует и ранжирует найденные chunks для RAG-контекста.

    Все post-retrieval шаги выполняются здесь, чтобы search.py оставался тонким:
    1. считаем noise score и удаляем явный мусор;
    2. считаем evidence по материалу и Tc;
    3. строим единый rank_score;
    4. мягко разнообразим выдачу по arxiv_id;
    5. возвращаем top-k в итоговом порядке.
    """

    ranked: list[RankedChunk] = []
    for row in rows:
        item = _make_ranked_chunk(
            row,
            material_norm=material_norm,
            prefer_tc_evidence=prefer_tc_evidence,
        )
        if item is not None:
            ranked.append(item)

    ranked.sort(key=lambda item: (item.rank_score, item.row[4]))

    selected: list[RankedChunk] = []
    selected_positions: set[int] = set()
    per_paper: dict[str, int] = defaultdict(int)

    for pos, item in enumerate(ranked):
        if per_paper[item.arxiv_id] >= max_chunks_per_paper:
            continue

        selected.append(item)
        selected_positions.add(pos)
        per_paper[item.arxiv_id] += 1

        if len(selected) >= top_k:
            break

    # Если релевантных статей мало, добираем остаток лучшими chunks без жесткого
    # ограничения по статье. Это сохраняет полезность поиска на маленьком индексе.
    if len(selected) < top_k:
        for pos, item in enumerate(ranked):
            if pos in selected_positions:
                continue

            selected.append(item)
            if len(selected) >= top_k:
                break

    selected.sort(key=lambda item: (item.rank_score, item.row[4]))
    return [item.row for item in selected]


# Старое имя оставлено как совместимая обертка, чтобы не ломать внешние вызовы.
def diversify_soft(
    rows: Sequence[SearchRow],
    *,
    top_k: int,
    max_chunks_per_paper: int = 2,
    material_norm: str | None = None,
) -> list[SearchRow]:
    return rerank_rows(
        rows,
        top_k=top_k,
        max_chunks_per_paper=max_chunks_per_paper,
        material_norm=material_norm,
        prefer_tc_evidence=False,
    )
