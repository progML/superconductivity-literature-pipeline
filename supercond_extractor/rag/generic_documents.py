"""Manage optional non-arXiv corpora, document matching, dense document retrieval, and answer context. Not evidence for the manuscript benchmark.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable

from supercond_extractor.rag.embeddings import TextEmbedder, vector_to_pg
from supercond_extractor.rag.search_utils import SearchRow, rerank_rows


@dataclass(frozen=True)
class DocumentChunk:
    chunk_index: int
    distance: float
    text: str
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class DocumentSource:
    source_id: str
    corpus_id: str
    document_id: str
    title: str | None
    authors: str | None
    year: int | None
    venue: str | None
    doi: str | None
    source_url: str | None
    source_type: str | None
    metadata: dict[str, Any]
    chunks: list[DocumentChunk]


@dataclass(frozen=True)
class DocumentAnswerContext:
    context_text: str
    sources: list[DocumentSource]


@dataclass(frozen=True)
class CorpusInfo:
    corpus_id: str
    title: str
    description: str | None = None
    kind: str = "generic"


@dataclass(frozen=True)
class RequestedDocument:
    """Документ, явно указанный пользователем в вопросе."""

    document_id: str
    title: str | None
    authors: str | None
    year: int | None
    match_kind: str
    match_query: str


@dataclass(frozen=True)
class RequestedDocumentDetection:
    """Результат детектора: был ли пользовательский запрос про конкретную статью."""

    document: RequestedDocument | None
    requested: bool
    reason: str | None = None
    query: str | None = None


GENERIC_RAG_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_corpora (
    corpus_id text PRIMARY KEY,
    title text NOT NULL,
    description text,
    kind text NOT NULL DEFAULT 'generic',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS rag_documents (
    document_id text PRIMARY KEY,
    corpus_id text NOT NULL REFERENCES rag_corpora(corpus_id) ON DELETE CASCADE,
    title text,
    authors text,
    year integer,
    venue text,
    doi text,
    source_url text,
    source_type text NOT NULL DEFAULT 'text',
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS rag_document_chunks (
    document_id text NOT NULL REFERENCES rag_documents(document_id) ON DELETE CASCADE,
    corpus_id text NOT NULL REFERENCES rag_corpora(corpus_id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    chunk_text text NOT NULL,
    embedding vector(768) NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    page_start integer,
    page_end integer,
    embedding_model text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_rag_document_chunks_corpus
ON rag_document_chunks (corpus_id);

CREATE INDEX IF NOT EXISTS idx_rag_document_chunks_document
ON rag_document_chunks (document_id);

CREATE INDEX IF NOT EXISTS idx_rag_document_chunks_embedding_hnsw
ON rag_document_chunks USING hnsw (embedding vector_cosine_ops);
"""


def ensure_generic_rag_schema(conn) -> None:
    """Создает универсальные таблицы для отдельных документных RAG-корпусов."""

    with conn.cursor() as cur:
        cur.execute(GENERIC_RAG_SCHEMA_SQL)
    conn.commit()


def upsert_corpus(
    conn,
    *,
    corpus_id: str,
    title: str,
    description: str | None = None,
    kind: str = "generic",
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rag_corpora (corpus_id, title, description, kind, updated_at)
            VALUES (%s, %s, %s, %s, now())
            ON CONFLICT (corpus_id) DO UPDATE SET
                title = EXCLUDED.title,
                description = EXCLUDED.description,
                kind = EXCLUDED.kind,
                updated_at = now()
            """,
            (corpus_id, title, description, kind),
        )
    conn.commit()


def list_generic_corpora(conn) -> list[CorpusInfo]:
    """Возвращает список универсальных корпусов. Если таблиц еще нет — пустой список."""

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT corpus_id, title, description, kind
                FROM rag_corpora
                ORDER BY corpus_id
                """
            )
            rows = cur.fetchall()
    except Exception:
        conn.rollback()
        return []

    return [
        CorpusInfo(
            corpus_id=row[0],
            title=row[1],
            description=row[2],
            kind=row[3] or "generic",
        )
        for row in rows
    ]


def _compact_text(text: str) -> str:
    return " ".join((text or "").split())


def _truncate_text(text: str, max_chars: int) -> str:
    compact = _compact_text(text)
    if max_chars <= 0 or len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def _metadata_get(metadata: Any, key: str, default: Any = None) -> Any:
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return default


def _group_rows_by_document(rows: Iterable[SearchRow]) -> OrderedDict[str, list[SearchRow]]:
    grouped: OrderedDict[str, list[SearchRow]] = OrderedDict()
    for row in rows:
        document_id = row[0]
        grouped.setdefault(document_id, []).append(row)
    return grouped


def _clean_document_chunk_for_llm(text: str) -> str:
    """Легкая очистка generic-документа перед LLM без доменных правок Tc."""

    value = text or ""
    value = value.replace("\x00", "")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    value = re.sub(r"[-_=]{10,}", " ", value)
    return value.strip()



_QUOTED_TITLE_RE = re.compile(r"[\"«“„](.{4,220}?)[\"»”]")
_AUTHOR_YEAR_RE = re.compile(
    r"\b([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё'’`\-]{2,})\s*[-, ]+\s*((?:19|20)\d{2})\b"
)
_AUTHOR_ET_AL_YEAR_RE = re.compile(
    r"\b([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё'’`\-]{2,})\s+(?:et\s+al\.?|и\s+др\.?)\s*[-, ]*\s*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_SPECIFIC_ARTICLE_RE = re.compile(
    r"\b(стать[еяию]|работ[аеуы]|paper|article|study)\b",
    re.IGNORECASE,
)


def _normalize_match_text(value: str | None) -> str:
    """Нормализует строку для простого устойчивого сопоставления документов."""

    text = (value or "").lower()
    # Часто в источниках встречаются HTML/subscripts и LaTeX-подобные обозначения.
    text = re.sub(r"<\/?sub>", "", text)
    text = text.replace("₂", "2").replace("₃", "3").replace("₄", "4")
    text = text.replace("₅", "5").replace("₆", "6").replace("₇", "7")
    text = text.replace("₈", "8").replace("₉", "9").replace("₀", "0")
    text = re.sub(r"[^a-zа-яё0-9]+", " ", text)
    return " ".join(text.split())


def _token_set(value: str | None) -> set[str]:
    return {token for token in _normalize_match_text(value).split() if len(token) >= 3}


def _extract_quoted_document_query(question: str) -> str | None:
    match = _QUOTED_TITLE_RE.search(question or "")
    if not match:
        return None
    value = _compact_text(match.group(1))
    return value if len(value) >= 4 else None


def _extract_author_year_query(question: str) -> tuple[str, int] | None:
    """Извлекает упоминание вида 'Rossi 2024', 'Upadhyay-2024', 'Rossi et al. 2024'."""

    text = question or ""

    # Сначала ловим более специфичный вариант, иначе обычный regex может схватить 'al 2024'.
    match = _AUTHOR_ET_AL_YEAR_RE.search(text)
    if match:
        author = match.group(1).strip()
        year = int(match.group(2))
        return author, year

    match = _AUTHOR_YEAR_RE.search(text)
    if not match:
        return None
    author = match.group(1).strip()
    year = int(match.group(2))
    return author, year


def _looks_like_specific_article_question(question: str) -> bool:
    return bool(_SPECIFIC_ARTICLE_RE.search(question or ""))


def _fetch_documents_for_matching(conn, corpus_id: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT document_id, title, authors, year, venue, doi, source_url, metadata
            FROM rag_documents
            WHERE corpus_id = %s
            ORDER BY updated_at DESC NULLS LAST, document_id
            """,
            (corpus_id,),
        )
        rows = cur.fetchall()

    docs: list[dict[str, Any]] = []
    for row in rows:
        metadata = row[7] or {}
        if not isinstance(metadata, dict):
            metadata = {}
        docs.append(
            {
                "document_id": row[0],
                "title": row[1],
                "authors": row[2],
                "year": row[3],
                "venue": row[4],
                "doi": row[5],
                "source_url": row[6],
                "metadata": metadata,
            }
        )
    return docs


def _document_match_blob(doc: dict[str, Any]) -> str:
    metadata = doc.get("metadata") or {}
    parts = [
        doc.get("document_id"),
        doc.get("title"),
        doc.get("authors"),
        doc.get("venue"),
        doc.get("doi"),
        doc.get("source_url"),
        metadata.get("filename") if isinstance(metadata, dict) else None,
        metadata.get("source_file") if isinstance(metadata, dict) else None,
        metadata.get("original_filename") if isinstance(metadata, dict) else None,
    ]
    return " ".join(str(part) for part in parts if part)


def _score_title_match(query: str, doc: dict[str, Any]) -> float:
    query_norm = _normalize_match_text(query)
    if not query_norm:
        return 0.0

    title_norm = _normalize_match_text(doc.get("title"))
    id_norm = _normalize_match_text(doc.get("document_id"))
    blob_norm = _normalize_match_text(_document_match_blob(doc))

    score = 0.0
    for candidate_norm, exact_score, contains_score in [
        (title_norm, 100.0, 92.0),
        (id_norm, 88.0, 82.0),
        (blob_norm, 78.0, 72.0),
    ]:
        if not candidate_norm:
            continue
        if query_norm == candidate_norm:
            score = max(score, exact_score)
        elif query_norm in candidate_norm or candidate_norm in query_norm:
            score = max(score, contains_score)

    query_tokens = _token_set(query_norm)
    blob_tokens = _token_set(blob_norm)
    if query_tokens and blob_tokens:
        overlap = len(query_tokens & blob_tokens) / max(len(query_tokens), 1)
        # Для длинных названий overlap почти всегда надежен, если совпало >= 60% слов.
        if overlap >= 0.60:
            score = max(score, 60.0 + overlap * 20.0)

    return score


def _find_document_by_title(conn, corpus_id: str, title_query: str) -> RequestedDocument | None:
    docs = _fetch_documents_for_matching(conn, corpus_id)
    if not docs:
        return None

    ranked = sorted(
        ((_score_title_match(title_query, doc), doc) for doc in docs),
        key=lambda item: item[0],
        reverse=True,
    )
    best_score, best_doc = ranked[0]
    if best_score < 65.0:
        return None

    return RequestedDocument(
        document_id=str(best_doc["document_id"]),
        title=best_doc.get("title"),
        authors=best_doc.get("authors"),
        year=best_doc.get("year"),
        match_kind="quoted_title",
        match_query=title_query,
    )


def _find_document_by_author_year(
    conn,
    corpus_id: str,
    *,
    author: str,
    year: int,
) -> RequestedDocument | None:
    docs = _fetch_documents_for_matching(conn, corpus_id)
    if not docs:
        return None

    author_norm = _normalize_match_text(author)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for doc in docs:
        blob = _document_match_blob(doc)
        blob_norm = _normalize_match_text(blob)
        doc_year = doc.get("year")
        year_in_blob = str(year) in blob_norm
        author_in_blob = bool(author_norm and author_norm in blob_norm)
        if not author_in_blob:
            continue

        score = 60.0
        # В импортированных текстах year/authors иногда пустые, но document_id/filename обычно
        # содержит надежный ключ вида Rossi-2024-ACSNano. Поэтому year_in_blob достаточно важен.
        if doc_year == year:
            score += 35.0
        elif year_in_blob:
            score += 25.0
        if author_norm in _normalize_match_text(doc.get("authors")):
            score += 10.0
        if author_norm in _normalize_match_text(doc.get("title")):
            score += 5.0
        if author_norm in _normalize_match_text(str(doc.get("document_id"))):
            score += 8.0
        candidates.append((score, doc))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_doc = candidates[0]
    if best_score < 80.0:
        return None

    return RequestedDocument(
        document_id=str(best_doc["document_id"]),
        title=best_doc.get("title"),
        authors=best_doc.get("authors"),
        year=best_doc.get("year"),
        match_kind="author_year",
        match_query=f"{author} {year}",
    )


def detect_requested_document(conn, *, question: str, corpus_id: str) -> RequestedDocumentDetection:
    """Пытается понять, просит ли пользователь ответить по конкретной статье.

    Важно: если статья явно указана, но не найдена, лучше не запускать обычный поиск
    по всему корпусу, иначе LLM ответит по тематически похожой, но неправильной статье.
    """

    quoted = _extract_quoted_document_query(question)
    if quoted:
        doc = _find_document_by_title(conn, corpus_id, quoted)
        if doc is not None:
            return RequestedDocumentDetection(document=doc, requested=True, query=quoted)
        return RequestedDocumentDetection(
            document=None,
            requested=True,
            reason="quoted_title_not_found",
            query=quoted,
        )

    author_year = _extract_author_year_query(question)
    if author_year:
        # Для маленького научного корпуса конструкция вида "Rossi 2024" почти всегда означает
        # конкретную статью. Не требуем слов paper/article/статья: в англоязычном вопросе
        # пользователь часто пишет просто "In Rossi 2024, why ...".
        # Если документ не найден, намеренно не делаем fallback на общий поиск по корпусу,
        # чтобы не ответить по тематически близкой, но другой статье.
        author, year = author_year
        doc = _find_document_by_author_year(conn, corpus_id, author=author, year=year)
        if doc is not None:
            return RequestedDocumentDetection(document=doc, requested=True, query=f"{author} {year}")
        return RequestedDocumentDetection(
            document=None,
            requested=True,
            reason="author_year_not_found",
            query=f"{author} {year}",
        )

    return RequestedDocumentDetection(document=None, requested=False)


def retrieve_document_rows(
    *,
    conn,
    embedder: TextEmbedder,
    question: str,
    corpus_id: str,
    top_k: int = 12,
    candidate_multiplier: int = 8,
    max_chunks_per_document: int = 2,
    document_id: str | None = None,
) -> list[SearchRow]:
    """Выполняет semantic search внутри generic corpus_id.

    Если document_id задан, поиск жестко ограничивается одной статьей/документом.
    Это защищает от ситуации, когда вопрос задан про конкретную статью, но vector search
    находит тематически похожие фрагменты из другой статьи.
    """

    query_embedding = embedder.encode_query(question)
    query_vector = vector_to_pg(query_embedding)
    candidate_limit = max(top_k * candidate_multiplier, top_k)

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                c.document_id,
                c.chunk_index,
                c.chunk_text,
                jsonb_build_object(
                    'corpus_id', d.corpus_id,
                    'document_id', d.document_id,
                    'title', d.title,
                    'authors', d.authors,
                    'year', d.year,
                    'venue', d.venue,
                    'doi', d.doi,
                    'source_url', d.source_url,
                    'source_type', d.source_type,
                    'document_metadata', d.metadata,
                    'chunk_metadata', c.metadata,
                    'page_start', c.page_start,
                    'page_end', c.page_end
                ) AS metadata,
                c.embedding <=> %s::vector AS distance
            FROM rag_document_chunks c
            JOIN rag_documents d ON d.document_id = c.document_id
            WHERE c.corpus_id = %s
              AND (%s::text IS NULL OR c.document_id = %s::text)
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (query_vector, corpus_id, document_id, document_id, query_vector, candidate_limit),
        )
        rows = cur.fetchall()

    # Используем существующий noise-filter/rerank, но без superconductivity-фильтров.
    return rerank_rows(
        rows,
        top_k=top_k,
        max_chunks_per_paper=max_chunks_per_document,
        material_norm=None,
        prefer_tc_evidence=False,
    )


def _make_document_source(
    *,
    source_number: int,
    document_id: str,
    rows: list[SearchRow],
    max_chunks_per_document: int,
    max_chars_per_chunk: int,
) -> DocumentSource | None:
    if not rows:
        return None

    first_metadata = rows[0][3] or {}
    chunks: list[DocumentChunk] = []

    for row in rows[:max_chunks_per_document]:
        _, chunk_index, text, metadata, distance = row
        cleaned = _clean_document_chunk_for_llm(text)
        if not cleaned:
            continue
        chunks.append(
            DocumentChunk(
                chunk_index=int(chunk_index),
                distance=float(distance),
                text=_truncate_text(cleaned, max_chars_per_chunk),
                page_start=_metadata_get(metadata, "page_start"),
                page_end=_metadata_get(metadata, "page_end"),
            )
        )

    if not chunks:
        return None

    return DocumentSource(
        source_id=f"S{source_number}",
        corpus_id=_metadata_get(first_metadata, "corpus_id", ""),
        document_id=document_id,
        title=_metadata_get(first_metadata, "title"),
        authors=_metadata_get(first_metadata, "authors"),
        year=_metadata_get(first_metadata, "year"),
        venue=_metadata_get(first_metadata, "venue"),
        doi=_metadata_get(first_metadata, "doi"),
        source_url=_metadata_get(first_metadata, "source_url"),
        source_type=_metadata_get(first_metadata, "source_type"),
        metadata=_metadata_get(first_metadata, "document_metadata", {}) or {},
        chunks=chunks,
    )


def _render_document_context_text(question: str, sources: list[DocumentSource], max_total_chars: int) -> str:
    lines: list[str] = []

    if question:
        lines.append(f"Вопрос пользователя: {question}")
        lines.append("")

    lines.append("Ниже приведены только найденные фрагменты документов.")
    lines.append("Отвечай строго по этим фрагментам: если утверждения нет в фрагментах, напиши, что в найденном контексте этого нет.")
    lines.append("Не используй внешние знания, память модели, догадки и общие знания по теме.")
    lines.append("Каждый существенный вывод должен иметь ссылку на источник вида [S1], [S2].")
    lines.append("")

    for source in sources:
        lines.append(f"[{source.source_id}] document_id: {source.document_id}")
        lines.append(f"title: {source.title or 'unknown'}")
        if source.authors:
            lines.append(f"authors: {source.authors}")
        if source.year:
            lines.append(f"year: {source.year}")
        if source.venue:
            lines.append(f"venue: {source.venue}")
        if source.doi:
            lines.append(f"doi: {source.doi}")
        if source.source_url:
            lines.append(f"source_url: {source.source_url}")

        for idx, chunk in enumerate(source.chunks, start=1):
            page_bits = []
            if chunk.page_start is not None:
                page_bits.append(f"page_start={chunk.page_start}")
            if chunk.page_end is not None and chunk.page_end != chunk.page_start:
                page_bits.append(f"page_end={chunk.page_end}")
            page_suffix = f" ({', '.join(page_bits)})" if page_bits else ""
            lines.append(f"[{source.source_id}.{idx}] evidence{page_suffix}:")
            lines.append(chunk.text)

        lines.append("")

    context_text = "\n".join(lines).strip()
    if max_total_chars > 0 and len(context_text) > max_total_chars:
        context_text = context_text[: max_total_chars - 1].rstrip() + "…"
    return context_text


def build_document_answer_context(
    rows: list[SearchRow],
    *,
    question: str = "",
    max_documents: int = 5,
    max_chunks_per_document: int = 2,
    max_chars_per_chunk: int = 1400,
    max_total_chars: int = 14000,
) -> DocumentAnswerContext:
    if max_documents <= 0:
        raise ValueError("max_documents must be positive")
    if max_chunks_per_document <= 0:
        raise ValueError("max_chunks_per_document must be positive")

    grouped = _group_rows_by_document(rows)
    sources: list[DocumentSource] = []

    for document_id, document_rows in grouped.items():
        if len(sources) >= max_documents:
            break
        source = _make_document_source(
            source_number=len(sources) + 1,
            document_id=document_id,
            rows=document_rows,
            max_chunks_per_document=max_chunks_per_document,
            max_chars_per_chunk=max_chars_per_chunk,
        )
        if source is not None:
            sources.append(source)

    return DocumentAnswerContext(
        context_text=_render_document_context_text(question, sources, max_total_chars),
        sources=sources,
    )
