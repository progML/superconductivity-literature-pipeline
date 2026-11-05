"""Connect to PostgreSQL and persist extraction payloads and extraction status with explicit commits and rollbacks.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import psycopg2
from psycopg2.extras import execute_batch


def get_pg_conn(host: str, db: str, user: str, password: str, port: int = 5432):
    """Создает подключение к PostgreSQL"""

    return psycopg2.connect(
        host=host,
        dbname=db,
        user=user,
        password=password,
        port=port,
    )


def update_payload(conn, rows):
    """Обновляет JSONB payload для набора статей.

    На вход ожидается список или другой итерируемый объект с парами:
         (arxiv_id, payload_json)

    В БД payload записывается в поле arxiv_paper.payload.
    Значение приводится к jsonb на стороне PostgreSQL.
    """

    try:
        with conn.cursor() as cur:
            execute_batch(
                cur,
                """
                UPDATE arxiv_paper
                SET payload = %s::jsonb
                WHERE arxiv_id = %s
                """,
                [(payload, arxiv_id) for arxiv_id, payload in rows],
                page_size=50,
            )

        conn.commit()

    except Exception:
        conn.rollback()
        raise


def update_status(conn, arxiv_id: str, status: str):
    """Создает или обновляет статус обработки статьи.

    Если запись для arxiv_id уже есть, обновляется статус и поле updated_at.
    Если записи еще нет, создается новая.
    """

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO arxiv_processing_status (arxiv_id, status)
                VALUES (%s, %s) ON CONFLICT (arxiv_id)
                    DO
                UPDATE SET
                    status = EXCLUDED.status,
                    updated_at = now()
                """,
                (arxiv_id, status),
            )

        conn.commit()

    except Exception:
        conn.rollback()
        raise
