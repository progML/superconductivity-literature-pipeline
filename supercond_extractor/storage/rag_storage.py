"""Select indexable papers, track vector-index state, and atomically replace the chunks for each publication.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from __future__ import annotations

import json
from typing import Any

from psycopg2.extras import execute_batch


PaperRow = dict[str, Any]
ChunkRow = tuple[
    str,        # arxiv_id
    int,        # chunk_index
    str,        # text
    str,        # embedding as pgvector string
    str,        # metadata json
    int | None, # page_from
    int | None, # page_to
    str,        # extractor_version
    str,        # embedding_model
]


def _payload_to_dict(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def fetch_papers_for_rag_index(
    conn,
    selected_arxiv_ids: list[str] | None,
    limit: int | None,
    include_done: bool = False,
) -> list[PaperRow]:
    """Возвращает статьи для RAG-индексации.

    Если selected_arxiv_ids задан, порядок ID сохраняется.
    Если не задан, берутся статьи с осмысленным payload и material_status.
    """

    with conn.cursor() as cur:
        if selected_arxiv_ids is not None:
            cur.execute(
                """
                SELECT arxiv_id, title, categories, payload
                FROM arxiv_paper
                WHERE arxiv_id = ANY(%s)
                """,
                (selected_arxiv_ids,),
            )
            rows = cur.fetchall()
            by_id = {
                row[0]: {
                    "arxiv_id": row[0],
                    "title": row[1],
                    "categories": row[2],
                    "payload": _payload_to_dict(row[3]),
                }
                for row in rows
            }
            return [by_id[aid] for aid in selected_arxiv_ids if aid in by_id]

        done_filter = "" if include_done else "AND COALESCE(r.status, 'NEW') <> 'DONE'"
        limit_sql = "LIMIT %s" if limit is not None else ""
        params: tuple[Any, ...] = (limit,) if limit is not None else ()

        cur.execute(
            f"""
            SELECT p.arxiv_id, p.title, p.categories, p.payload
            FROM arxiv_paper p
            LEFT JOIN rag_index_status r ON r.arxiv_id = p.arxiv_id
            WHERE p.payload IS NOT NULL
              AND p.payload->>'material_status' IN (
                'done',
                'material_family',
                'material_multi_primary'
                )
              {done_filter}
            ORDER BY p.arxiv_id
            {limit_sql}
            """,
            params,
        )
        rows = cur.fetchall()

    return [
        {
            "arxiv_id": row[0],
            "title": row[1],
            "categories": row[2],
            "payload": _payload_to_dict(row[3]),
        }
        for row in rows
    ]


def upsert_rag_status_processing(
    conn,
    arxiv_id: str,
    s3_key: str,
    embedding_model: str,
    extractor_version: str,
):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rag_index_status (
                arxiv_id,
                s3_key,
                status,
                chunks_count,
                embedding_model,
                extractor_version,
                error_message,
                started_at,
                updated_at
            )
            VALUES (%s, %s, 'PROCESSING', 0, %s, %s, NULL, now(), now())
            ON CONFLICT (arxiv_id) DO UPDATE SET
                s3_key = EXCLUDED.s3_key,
                status = 'PROCESSING',
                chunks_count = 0,
                embedding_model = EXCLUDED.embedding_model,
                extractor_version = EXCLUDED.extractor_version,
                error_message = NULL,
                started_at = now(),
                updated_at = now()
            """,
            (arxiv_id, s3_key, embedding_model, extractor_version),
        )
    conn.commit()


def mark_rag_status_done(conn, arxiv_id: str, chunks_count: int):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE rag_index_status
            SET status = 'DONE',
                chunks_count = %s,
                error_message = NULL,
                indexed_at = now(),
                updated_at = now()
            WHERE arxiv_id = %s
            """,
            (chunks_count, arxiv_id),
        )
    conn.commit()


def mark_rag_status_failed(conn, arxiv_id: str, error_message: str):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE rag_index_status
            SET status = 'FAILED',
                error_message = %s,
                updated_at = now()
            WHERE arxiv_id = %s
            """,
            (error_message[:4000], arxiv_id),
        )
    conn.commit()


def replace_paper_chunks(conn, arxiv_id: str, rows: list[ChunkRow], page_size: int = 50):
    """Полностью заменяет chunks одной статьи.

    Удаление старых chunks важно: если после переиндексации chunks стало меньше,
    старые хвостовые chunk_index иначе останутся в базе.
    """

    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM paper_chunks WHERE arxiv_id = %s", (arxiv_id,))

            if rows:
                execute_batch(
                    cur,
                    """
                    INSERT INTO paper_chunks (
                        arxiv_id,
                        chunk_index,
                        text,
                        embedding,
                        metadata,
                        page_from,
                        page_to,
                        extractor_version,
                        embedding_model,
                        updated_at
                    )
                    VALUES (
                        %s,
                        %s,
                        %s,
                        %s::vector,
                        %s::jsonb,
                        %s,
                        %s,
                        %s,
                        %s,
                        now()
                    )
                    """,
                    rows,
                    page_size=page_size,
                )

        conn.commit()
    except Exception:
        conn.rollback()
        raise
