"""Retrieve pgvector cosine-distance candidates, apply inferred metadata filters and domain-aware reranking, and retry without mandatory filters if too few results remain. No lexical BM25 search is implemented here.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from supercond_extractor.rag.embeddings import TextEmbedder, vector_to_pg
from supercond_extractor.rag.query_parser import QueryFilters, parse_query_filters
from supercond_extractor.rag.search_utils import rerank_rows


# Строка результата поиска в том же формате, который уже использует search.py:
# arxiv_id, chunk_index, text, metadata, distance
SearchRow = tuple[str, int, str, dict[str, Any], float]


def _build_where_clause(filters: QueryFilters) -> tuple[str, list[Any]]:
    """Собирает SQL-фильтры по автоматически извлеченным признакам запроса.

    Пользователь не передает material/tc/dimensionality вручную. Эти признаки
    извлекаются из обычного вопроса в query_parser.py, а здесь превращаются
    в SQL-условия по metadata.
    """

    where_parts: list[str] = []
    params: list[Any] = []

    if filters.material_norm:
        where_parts.append("metadata->'material_norm' ? %s")
        params.append(filters.material_norm)

    if filters.dimensionality:
        where_parts.append("metadata->>'dimensionality' = %s")
        params.append(filters.dimensionality)

    if filters.unconventional is not None:
        where_parts.append("(metadata->>'unconventional')::boolean = %s")
        params.append(filters.unconventional)

    if filters.paper_type:
        where_parts.append("metadata->>'type' = %s")
        params.append(filters.paper_type)

    if filters.tc_min is not None:
        where_parts.append("metadata->>'tc_K' IS NOT NULL")
        where_parts.append("(metadata->>'tc_K')::double precision >= %s")
        params.append(filters.tc_min)

    if filters.tc_max is not None:
        where_parts.append("metadata->>'tc_K' IS NOT NULL")
        where_parts.append("(metadata->>'tc_K')::double precision <= %s")
        params.append(filters.tc_max)

    if not where_parts:
        return "", params

    return "WHERE " + " AND ".join(where_parts), params


def _question_prefers_tc_evidence(question: str, filters: QueryFilters) -> bool:
    """Определяет, нужно ли сильнее поднимать chunks с явным Tc evidence."""

    q = question.lower()

    if filters.tc_min is not None or filters.tc_max is not None:
        return True

    tc_markers = (
        "tc",
        "t_c",
        "t<sub>c</sub>",
        "critical temperature",
        "transition temperature",
        "критическ",
        "температур",
        "сверхпроводящ",
    )

    return any(marker in q for marker in tc_markers)


def _execute_vector_search(
    *,
    conn,
    query_vector: str,
    filters: QueryFilters | None,
    candidate_limit: int,
) -> list[SearchRow]:
    """Выполняет pgvector-поиск, при необходимости с metadata-фильтрами."""

    where_sql = ""
    where_params: list[Any] = []

    if filters is not None:
        where_sql, where_params = _build_where_clause(filters)

    sql_params: list[Any] = [query_vector]
    sql_params.extend(where_params)
    sql_params.extend([query_vector, candidate_limit])

    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                arxiv_id,
                chunk_index,
                text,
                metadata,
                embedding <=> %s::vector AS distance
            FROM paper_chunks
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            sql_params,
        )
        rows = cur.fetchall()

    return rows


def retrieve_rag_rows(
    *,
    conn,
    embedder: TextEmbedder,
    question: str,
    top_k: int = 12,
    candidate_multiplier: int = 8,
    fallback_min_rows: int = 3,
) -> tuple[list[SearchRow], QueryFilters, bool]:
    """Ищет и ранжирует chunks для RAG.

    Возвращает:
    1. rows — уже отранжированные строки для answer_context.py;
    2. filters — автоматически извлеченные фильтры;
    3. used_fallback — был ли выполнен fallback без строгих metadata-фильтров.

    Fallback нужен, чтобы пользовательский вопрос не ломался, если rule-based
    parser извлек слишком жесткий фильтр или если в базе пока мало статей.
    """

    filters = parse_query_filters(question)
    prefer_tc_evidence = _question_prefers_tc_evidence(question, filters)

    query_embedding = embedder.encode_query(question)
    query_vector = vector_to_pg(query_embedding)

    candidate_limit = max(top_k * candidate_multiplier, top_k)

    raw_rows = _execute_vector_search(
        conn=conn,
        query_vector=query_vector,
        filters=filters,
        candidate_limit=candidate_limit,
    )

    rows = rerank_rows(
        raw_rows,
        top_k=top_k,
        max_chunks_per_paper=2,
        material_norm=filters.material_norm,
        prefer_tc_evidence=prefer_tc_evidence,
    )

    used_fallback = False

    if len(rows) < fallback_min_rows:
        raw_rows = _execute_vector_search(
            conn=conn,
            query_vector=query_vector,
            filters=None,
            candidate_limit=candidate_limit,
        )

        rows = rerank_rows(
            raw_rows,
            top_k=top_k,
            max_chunks_per_paper=2,
            material_norm=filters.material_norm,
            prefer_tc_evidence=prefer_tc_evidence,
        )

        used_fallback = True

    return rows, filters, used_fallback


def filters_to_public_dict(filters: QueryFilters) -> dict[str, Any]:
    """Возвращает фильтры в удобном JSON-виде для debug-отображения на сайте."""

    return {
        key: value
        for key, value in asdict(filters).items()
        if value is not None
    }
