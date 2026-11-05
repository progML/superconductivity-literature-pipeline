"""Group ranked chunks by source, bound per-paper evidence, and build source labels and language-model context. This original context renderer contains legacy Russian instructions.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable

from supercond_extractor.rag.search_utils import SearchRow


@dataclass(frozen=True)
class ContextChunk:
    """Один фрагмент текста, выбранный как evidence для ответа."""

    chunk_index: int
    distance: float
    text: str


@dataclass(frozen=True)
class ContextSource:
    """Один источник для ответа: статья и выбранные chunks из нее."""

    source_id: str
    arxiv_id: str
    title: str | None
    material: Any
    material_plain: Any
    tc_K: Any
    dimensionality: Any
    paper_type: Any
    unconventional: Any
    s3_key: str | None
    chunks: list[ContextChunk]


@dataclass(frozen=True)
class AnswerContext:
    """Готовый контекст для LLM и структурированный список источников."""

    context_text: str
    sources: list[ContextSource]


# CJK-диапазоны чистим только перед LLM. Текст в БД и retrieval не меняются.
_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef\uac00-\ud7af]"
)


def _metadata_get(metadata: Any, key: str, default: Any = None) -> Any:
    """Безопасно читает поле metadata, даже если psycopg2 вернул не dict."""

    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return default


def _compact_text(text: str) -> str:
    """Нормализует пробелы, чтобы LLM не получала склеенный многострочный мусор."""

    return " ".join((text or "").split())


def clean_chunk_for_llm(text: str) -> str:
    """Очищает evidence-фрагмент перед передачей в LLM.

    Важно: это не меняет текст в базе и не влияет на поиск. Очистка нужна только
    для финального RAG-контекста, чтобы модель не копировала PDF/OCR-мусор.
    """

    if not text:
        return ""

    text = str(text)

    # Убираем китайские/японские/корейские символы, которые иногда возникают
    # из-за битой кодировки PDF или мультиязычных фрагментов.
    text = _CJK_RE.sub("", text)

    # LaTeX-маркеры часто уходят в ответ как La$_{2-x}$Sr$_x$CuO$_4$.
    # Сами символы формулы оставляем, служебные доллары убираем.
    text = text.replace("$", "")

    # Убираем длинные последовательности одинаковых букв из рисунков/табличного шума.
    text = re.sub(r"\b([A-Za-zА-Яа-я])\1{6,}\b", " ", text)

    # Убираем длинные линии и декоративные разделители.
    text = re.sub(r"[-_=]{8,}", " ", text)

    # Сжимаем пробелы после очистки.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _truncate_text(text: str, max_chars: int) -> str:
    """Обрезает evidence chunk по символам, сохраняя читаемый хвост."""

    compact = _compact_text(text)
    if max_chars <= 0 or len(compact) <= max_chars:
        return compact

    return compact[: max_chars - 1].rstrip() + "…"


def _format_value(value: Any) -> str:
    """Форматирует metadata для текстового контекста."""

    if value is None:
        return "unknown"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "unknown"
    return str(value)


def _group_rows_by_paper(rows: Iterable[SearchRow]) -> OrderedDict[str, list[SearchRow]]:
    """Группирует найденные chunks по статье, сохраняя порядок reranking."""

    grouped: OrderedDict[str, list[SearchRow]] = OrderedDict()
    for row in rows:
        arxiv_id = row[0]
        grouped.setdefault(arxiv_id, []).append(row)
    return grouped


def _make_source(
    *,
    source_number: int,
    arxiv_id: str,
    rows: list[SearchRow],
    max_chunks_per_paper: int,
    max_chars_per_chunk: int,
) -> ContextSource | None:
    """Создает один источник контекста из группы chunks одной статьи."""

    if not rows:
        return None

    first_metadata = rows[0][3] or {}
    selected_chunks: list[ContextChunk] = []

    for row in rows[:max_chunks_per_paper]:
        _, chunk_index, text, _, distance = row
        cleaned_text = clean_chunk_for_llm(text)
        if not cleaned_text:
            continue
        selected_chunks.append(
            ContextChunk(
                chunk_index=chunk_index,
                distance=float(distance),
                text=_truncate_text(cleaned_text, max_chars_per_chunk),
            )
        )

    if not selected_chunks:
        return None

    return ContextSource(
        source_id=f"S{source_number}",
        arxiv_id=arxiv_id,
        title=_metadata_get(first_metadata, "title"),
        material=_metadata_get(first_metadata, "material"),
        material_plain=_metadata_get(first_metadata, "material_plain"),
        tc_K=_metadata_get(first_metadata, "tc_K"),
        dimensionality=_metadata_get(first_metadata, "dimensionality"),
        paper_type=_metadata_get(first_metadata, "type"),
        unconventional=_metadata_get(first_metadata, "unconventional"),
        s3_key=_metadata_get(first_metadata, "s3_key"),
        chunks=selected_chunks,
    )


def _render_context_text(question: str, sources: list[ContextSource], max_total_chars: int) -> str:
    """Собирает компактный текстовый контекст, который можно передать в LLM."""

    lines: list[str] = []
    if question:
        lines.append(f"Вопрос пользователя: {question}")
        lines.append("")

    lines.append("Используй только приведенные ниже источники. Если данных недостаточно, скажи об этом явно.")
    lines.append("Не придумывай значения Tc, материалы или выводы, которых нет в источниках.")
    lines.append("")

    for source in sources:
        lines.append(f"[{source.source_id}] arxiv_id: {source.arxiv_id}")
        lines.append(f"title: {_format_value(source.title)}")
        lines.append(f"material: {_format_value(source.material_plain or source.material)}")
        lines.append(f"tc_K: {_format_value(source.tc_K)}")
        lines.append(f"dimensionality: {_format_value(source.dimensionality)}")
        lines.append(f"type: {_format_value(source.paper_type)}")
        lines.append(f"unconventional: {_format_value(source.unconventional)}")

        for idx, chunk in enumerate(source.chunks, start=1):
            # chunk_index/distance оставляем в структуре источников для карточек,
            # но не кладем в LLM-контекст, чтобы модель не повторяла технические детали.
            lines.append(f"[{source.source_id}.{idx}] evidence:")
            lines.append(chunk.text)

        lines.append("")

    context_text = "\n".join(lines).strip()
    if max_total_chars > 0 and len(context_text) > max_total_chars:
        context_text = context_text[: max_total_chars - 1].rstrip() + "…"

    return context_text


def build_answer_context(
    rows: list[SearchRow],
    *,
    question: str = "",
    max_papers: int = 5,
    max_chunks_per_paper: int = 2,
    max_chars_per_chunk: int = 1200,
    max_total_chars: int = 12000,
) -> AnswerContext:
    """Строит компактный RAG-контекст из результатов поиска.

    Важно: эта функция не делает новый поиск и не меняет ранжирование. Она берет
    уже очищенные и rerank-нутые rows из search.py, группирует их по arxiv_id и
    оставляет несколько лучших evidence chunks на статью. Поэтому search.py
    остается ответственным за retrieval, а этот модуль — только за упаковку
    контекста для будущего /ask и локальной LLM.
    """

    if max_papers <= 0:
        raise ValueError("max_papers must be positive")
    if max_chunks_per_paper <= 0:
        raise ValueError("max_chunks_per_paper must be positive")

    grouped = _group_rows_by_paper(rows)
    sources: list[ContextSource] = []

    for arxiv_id, paper_rows in grouped.items():
        if len(sources) >= max_papers:
            break

        source = _make_source(
            source_number=len(sources) + 1,
            arxiv_id=arxiv_id,
            rows=paper_rows,
            max_chunks_per_paper=max_chunks_per_paper,
            max_chars_per_chunk=max_chars_per_chunk,
        )
        if source is not None:
            sources.append(source)

    return AnswerContext(
        context_text=_render_context_text(question, sources, max_total_chars),
        sources=sources,
    )


def format_sources_for_console(sources: list[ContextSource]) -> str:
    """Форматирует источники коротким списком для отладочного CLI-вывода."""

    if not sources:
        return "Источники не найдены."

    lines: list[str] = []
    for source in sources:
        chunk_indices = ", ".join(str(chunk.chunk_index) for chunk in source.chunks)
        lines.append(
            f"[{source.source_id}] {source.arxiv_id} | "
            f"{_format_value(source.title)} | "
            f"material={_format_value(source.material_plain or source.material)} | "
            f"tc_K={_format_value(source.tc_K)} | "
            f"chunks={chunk_indices}"
        )

    return "\n".join(lines)
