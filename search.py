"""Command-line inspection of vector candidates, inferred domain constraints, reranking, and grouped answer context; this is not a BM25 or four-system benchmark runner.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import argparse
from typing import Any

import psycopg2

from supercond_extractor.rag.answer_context import build_answer_context, format_sources_for_console
from supercond_extractor.rag.embeddings import EmbeddingConfig, TextEmbedder, vector_to_pg
from supercond_extractor.rag.query_parser import QueryFilters, parse_query_filters
from supercond_extractor.rag.search_utils import SearchRow, rerank_rows


def load_known_material_norms(conn) -> set[str]:
    """Загружает нормализованные материалы, которые уже есть в RAG-индексе."""

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT value
            FROM paper_chunks,
                 jsonb_array_elements_text(metadata->'material_norm') AS value
            WHERE metadata ? 'material_norm'
            """
        )
        return {row[0] for row in cur.fetchall() if row[0]}


def _build_where(filters: QueryFilters) -> tuple[str, list[Any]]:
    """Собирает SQL-фильтры из обычного вопроса пользователя."""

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
        where_parts.append("metadata->>'tc_K' ~ '^[0-9]+(\\.[0-9]+)?$'")
        where_parts.append("(metadata->>'tc_K')::double precision >= %s")
        params.append(filters.tc_min)

    if filters.tc_max is not None:
        where_parts.append("metadata->>'tc_K' IS NOT NULL")
        where_parts.append("metadata->>'tc_K' ~ '^[0-9]+(\\.[0-9]+)?$'")
        where_parts.append("(metadata->>'tc_K')::double precision <= %s")
        params.append(filters.tc_max)

    if not where_parts:
        return "", []

    return "WHERE " + " AND ".join(where_parts), params


def _question_prefers_tc_evidence(question: str, filters: QueryFilters) -> bool:
    """Определяет, нужно ли повышать chunks с явным Tc-контекстом."""

    if filters.tc_min is not None or filters.tc_max is not None:
        return True

    q = question.lower()
    return any(
        marker in q
        for marker in (
            "tc",
            "t_c",
            "critical temperature",
            "transition temperature",
            "критическ",
            "температур",
        )
    )


def _fetch_vector_candidates(
    *,
    conn,
    query_vector: str,
    filters: QueryFilters | None,
    limit: int,
) -> list[SearchRow]:
    where_sql = ""
    where_params: list[Any] = []

    if filters is not None and filters.has_filters():
        where_sql, where_params = _build_where(filters)

    sql_params: list[Any] = [query_vector]
    sql_params.extend(where_params)
    sql_params.extend([query_vector, limit])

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
        return cur.fetchall()


def search_chunks(
    *,
    conn,
    embedder: TextEmbedder,
    question: str,
    top_k: int,
    max_chunks_per_paper: int,
) -> tuple[list[SearchRow], QueryFilters, bool]:
    """Ищет chunks по вопросу пользователя.

    Пользователь вводит только обычный текст вопроса. Фильтры по материалу,
    Tc, размерности и типу статьи извлекаются автоматически.
    """

    known_materials = load_known_material_norms(conn)
    filters = parse_query_filters(question, known_materials)

    query_embedding = embedder.encode_query(question)
    query_vector = vector_to_pg(query_embedding)
    candidate_limit = max(top_k * 6, 40)

    prefer_tc_evidence = _question_prefers_tc_evidence(question, filters)

    raw_rows = _fetch_vector_candidates(
        conn=conn,
        query_vector=query_vector,
        filters=filters,
        limit=candidate_limit,
    )
    rows = rerank_rows(
        raw_rows,
        top_k=top_k,
        max_chunks_per_paper=max_chunks_per_paper,
        material_norm=filters.material_norm,
        prefer_tc_evidence=prefer_tc_evidence,
    )

    used_fallback = False
    if filters.has_filters() and not rows:
        # Если автоматический фильтр оказался слишком строгим или все найденные
        # chunks оказались шумом, возвращаемся к обычному vector search, чтобы
        # пользователь не получил пустую выдачу.
        raw_rows = _fetch_vector_candidates(
            conn=conn,
            query_vector=query_vector,
            filters=None,
            limit=candidate_limit,
        )
        rows = rerank_rows(
            raw_rows,
            top_k=top_k,
            max_chunks_per_paper=max_chunks_per_paper,
            material_norm=filters.material_norm,
            prefer_tc_evidence=prefer_tc_evidence,
        )
        used_fallback = True

    return rows, filters, used_fallback


def _metadata_get(metadata: Any, key: str):
    if isinstance(metadata, dict):
        return metadata.get(key)
    return None


def _format_detected_filters(filters: QueryFilters) -> str:
    if not filters.has_filters():
        return "не найдены"

    parts: list[str] = []
    if filters.material_norm:
        parts.append(f"material_norm={filters.material_norm}")
    if filters.tc_min is not None:
        parts.append(f"tc_min={filters.tc_min:g}")
    if filters.tc_max is not None:
        parts.append(f"tc_max={filters.tc_max:g}")
    if filters.dimensionality:
        parts.append(f"dimensionality={filters.dimensionality}")
    if filters.unconventional is not None:
        parts.append(f"unconventional={filters.unconventional}")
    if filters.paper_type:
        parts.append(f"type={filters.paper_type}")
    return ", ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-chunks-per-paper", type=int, default=2)
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Собрать и вывести компактный контекст для будущего LLM-ответа вместо raw chunks.",
    )
    parser.add_argument("--context-max-papers", type=int, default=5)
    parser.add_argument("--context-max-chunks-per-paper", type=int, default=2)
    parser.add_argument("--context-max-chars-per-chunk", type=int, default=1200)
    parser.add_argument("--context-max-total-chars", type=int, default=12000)

    parser.add_argument("--pg-host", default="localhost")
    parser.add_argument("--pg-port", type=int, default=5432)
    parser.add_argument("--pg-db", required=True)
    parser.add_argument("--pg-user", required=True)
    parser.add_argument("--pg-password", required=True)

    parser.add_argument("--embedding-model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--embedding-device", default="cuda")
    parser.add_argument("--embedding-batch-size", type=int, default=16)

    args = parser.parse_args()

    conn = psycopg2.connect(
        host=args.pg_host,
        port=args.pg_port,
        dbname=args.pg_db,
        user=args.pg_user,
        password=args.pg_password,
    )

    try:
        embedder = TextEmbedder(
            EmbeddingConfig(
                model_name=args.embedding_model,
                device=args.embedding_device,
                batch_size=args.embedding_batch_size,
            )
        )

        rows, filters, used_fallback = search_chunks(
            conn=conn,
            embedder=embedder,
            question=args.question,
            top_k=args.top_k,
            max_chunks_per_paper=args.max_chunks_per_paper,
        )

        print(f"Автоматические фильтры: {_format_detected_filters(filters)}")
        if used_fallback:
            print("Фильтры не дали чистых результатов, выполнен fallback на обычный vector search.")
        print()

        if args.show_context:
            answer_context = build_answer_context(
                rows,
                question=args.question,
                max_papers=args.context_max_papers,
                max_chunks_per_paper=args.context_max_chunks_per_paper,
                max_chars_per_chunk=args.context_max_chars_per_chunk,
                max_total_chars=args.context_max_total_chars,
            )
            print("Источники для ответа:")
            print(format_sources_for_console(answer_context.sources))
            print()
            print("Контекст для LLM:")
            print("-" * 100)
            print(answer_context.context_text)
            return

        for i, (arxiv_id, chunk_index, text, metadata, distance) in enumerate(rows, start=1):
            print("=" * 100)
            print(f"#{i}")
            print(f"arxiv_id: {arxiv_id}")
            print(f"chunk_index: {chunk_index}")
            print(f"distance: {distance:.4f}")

            if metadata:
                print(f"title: {_metadata_get(metadata, 'title')}")
                print(f"material: {_metadata_get(metadata, 'material')}")
                print(f"material_plain: {_metadata_get(metadata, 'material_plain')}")
                print(f"tc_K: {_metadata_get(metadata, 'tc_K')}")
                print(f"dimensionality: {_metadata_get(metadata, 'dimensionality')}")
                print(f"type: {_metadata_get(metadata, 'type')}")
                print(f"unconventional: {_metadata_get(metadata, 'unconventional')}")

            print()
            print(text[:1200].replace("\n", " "))
            print()

    finally:
        conn.close()


if __name__ == "__main__":
    main()
