"""Import separate generic text corpora into document and chunk tables. This optional extension is outside the manuscript superconductivity experiments.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2.extras import execute_batch

from supercond_extractor.rag.chunker import clean_text_for_rag, split_text_into_chunks
from supercond_extractor.rag.embeddings import EmbeddingConfig, TextEmbedder, vector_to_pg
from supercond_extractor.rag.generic_documents import ensure_generic_rag_schema, upsert_corpus


HEADER_KEYS = {
    "title": "title",
    "authors": "authors",
    "author": "authors",
    "year": "year",
    "venue": "venue",
    "journal": "venue",
    "doi": "doi",
    "source_url": "source_url",
    "url": "source_url",
    "source": "source_url",
}


def _get_env_or_arg(value: str | None, env_name: str, default: str | None = None) -> str:
    if value:
        return value
    import os

    result = os.getenv(env_name, default)
    if not result:
        raise RuntimeError(f"Не задан параметр и переменная окружения {env_name}")
    return result


def connect_db(args):
    return psycopg2.connect(
        host=_get_env_or_arg(args.pg_host, "PGHOST", "localhost"),
        port=int(_get_env_or_arg(str(args.pg_port) if args.pg_port else None, "PGPORT", "5432")),
        dbname=_get_env_or_arg(args.pg_db, "PGDATABASE"),
        user=_get_env_or_arg(args.pg_user, "PGUSER"),
        password=_get_env_or_arg(args.pg_password, "PGPASSWORD"),
    )


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _safe_document_id(corpus_id: str, path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_.-]+", "_", path.stem).strip("_") or "document"
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{corpus_id}:{stem}:{digest}"


def _parse_header_and_body(text: str, fallback_title: str) -> tuple[dict[str, Any], str]:
    metadata: dict[str, Any] = {}
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    body_start = 0

    # Поддерживает простой верхний блок:
    # TITLE: ...
    # AUTHORS: ...
    # YEAR: 2024
    for idx, line in enumerate(lines[:30]):
        stripped = line.strip()
        if not stripped:
            if metadata:
                body_start = idx + 1
                break
            continue

        match = re.match(r"^([A-Za-z_ -]{2,20})\s*:\s*(.+)$", stripped)
        if not match:
            if metadata:
                body_start = idx
            break

        raw_key = match.group(1).strip().lower().replace(" ", "_").replace("-", "_")
        value = match.group(2).strip()
        key = HEADER_KEYS.get(raw_key)
        if not key:
            if metadata:
                body_start = idx
            break

        if key == "year":
            year_match = re.search(r"(?:19|20)\d{2}", value)
            if year_match:
                metadata[key] = int(year_match.group(0))
        else:
            metadata[key] = value
        body_start = idx + 1

    body = "\n".join(lines[body_start:]).strip()

    if not metadata.get("title"):
        for line in lines:
            stripped = line.strip()
            if stripped and not re.match(r"^([A-Za-z_ -]{2,20})\s*:", stripped):
                metadata["title"] = stripped[:240]
                break

    metadata.setdefault("title", fallback_title)
    return metadata, body or text


def _extract_chunk_pages(chunk: str) -> tuple[int | None, int | None]:
    pages = [int(item) for item in re.findall(r"\[PAGE\s+(\d+)\]", chunk, flags=re.IGNORECASE)]
    if not pages:
        return None, None
    return min(pages), max(pages)


def _iter_input_files(args) -> list[Path]:
    files: list[Path] = []
    if args.input_files:
        files.extend(Path(item) for item in args.input_files)
    if args.input_dir:
        root = Path(args.input_dir)
        for pattern in args.glob:
            files.extend(root.rglob(pattern))

    result = []
    seen = set()
    for path in files:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            result.append(path)
    return sorted(result)


def _upsert_document(conn, *, document: dict[str, Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rag_documents (
                document_id, corpus_id, title, authors, year, venue, doi,
                source_url, source_type, metadata, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, now())
            ON CONFLICT (document_id) DO UPDATE SET
                corpus_id = EXCLUDED.corpus_id,
                title = EXCLUDED.title,
                authors = EXCLUDED.authors,
                year = EXCLUDED.year,
                venue = EXCLUDED.venue,
                doi = EXCLUDED.doi,
                source_url = EXCLUDED.source_url,
                source_type = EXCLUDED.source_type,
                metadata = EXCLUDED.metadata,
                updated_at = now()
            """,
            (
                document["document_id"],
                document["corpus_id"],
                document.get("title"),
                document.get("authors"),
                document.get("year"),
                document.get("venue"),
                document.get("doi"),
                document.get("source_url"),
                document.get("source_type", "text"),
                json.dumps(document.get("metadata", {}), ensure_ascii=False),
            ),
        )
    conn.commit()


def _replace_document_chunks(conn, *, document_id: str, rows: list[tuple[Any, ...]], page_size: int) -> None:
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM rag_document_chunks WHERE document_id = %s", (document_id,))
            if rows:
                execute_batch(
                    cur,
                    """
                    INSERT INTO rag_document_chunks (
                        document_id, corpus_id, chunk_index, chunk_text, embedding,
                        metadata, page_start, page_end, embedding_model, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb, %s, %s, %s, now())
                    """,
                    rows,
                    page_size=page_size,
                )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def import_file(conn, embedder: TextEmbedder, args, path: Path) -> tuple[str, int]:
    text = clean_text_for_rag(_read_text(path))
    if not text.strip():
        raise ValueError(f"Файл пустой после чтения: {path}")

    metadata, body = _parse_header_and_body(text, fallback_title=path.stem)
    body = clean_text_for_rag(body)
    chunks = split_text_into_chunks(body, chunk_size=args.chunk_size, overlap=args.chunk_overlap)
    if not chunks:
        raise ValueError(f"Не получилось создать chunks: {path}")

    document_id = _safe_document_id(args.corpus_id, path)
    source_metadata = {
        "filename": path.name,
        "path": str(path),
        "importer": "import_text_corpus.py",
    }

    document = {
        "document_id": document_id,
        "corpus_id": args.corpus_id,
        "title": metadata.get("title"),
        "authors": metadata.get("authors"),
        "year": metadata.get("year"),
        "venue": metadata.get("venue"),
        "doi": metadata.get("doi"),
        "source_url": metadata.get("source_url"),
        "source_type": "text",
        "metadata": {**source_metadata, "header": metadata},
    }
    _upsert_document(conn, document=document)

    embeddings = embedder.encode_passages(chunks)
    rows: list[tuple[Any, ...]] = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        page_start, page_end = _extract_chunk_pages(chunk)
        chunk_metadata = {
            "filename": path.name,
            "chunk_index": idx,
        }
        rows.append(
            (
                document_id,
                args.corpus_id,
                idx,
                chunk,
                vector_to_pg(embedding),
                json.dumps(chunk_metadata, ensure_ascii=False),
                page_start,
                page_end,
                args.embedding_model,
            )
        )

    _replace_document_chunks(conn, document_id=document_id, rows=rows, page_size=args.batch_size)
    return document_id, len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import .txt/.md files into a separate generic RAG corpus.")

    parser.add_argument("--input-files", nargs="*", help="One or more .txt/.md files")
    parser.add_argument("--input-dir", help="Directory with text files")
    parser.add_argument("--glob", nargs="*", default=["*.txt", "*.md"], help="Glob patterns for --input-dir")

    parser.add_argument("--corpus-id", required=True, help="Example: moire_excitons")
    parser.add_argument("--corpus-title", required=True, help="Human readable corpus title")
    parser.add_argument("--corpus-description", default=None)

    parser.add_argument("--pg-host")
    parser.add_argument("--pg-port", type=int, default=None)
    parser.add_argument("--pg-db")
    parser.add_argument("--pg-user")
    parser.add_argument("--pg-password")

    parser.add_argument("--chunk-size", type=int, default=1800)
    parser.add_argument("--chunk-overlap", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--embedding-model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--embedding-device", default="cuda")
    parser.add_argument("--embedding-batch-size", type=int, default=16)

    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        parser.error("--chunk-overlap must be non-negative and smaller than --chunk-size")

    input_files = _iter_input_files(args)
    if not input_files:
        parser.error("No input files found. Use --input-files or --input-dir.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    log = logging.getLogger("import_text_corpus")

    conn = connect_db(args)
    try:
        ensure_generic_rag_schema(conn)
        upsert_corpus(
            conn,
            corpus_id=args.corpus_id,
            title=args.corpus_title,
            description=args.corpus_description,
            kind="generic",
        )

        embedder = TextEmbedder(
            EmbeddingConfig(
                model_name=args.embedding_model,
                device=args.embedding_device,
                batch_size=args.embedding_batch_size,
            )
        )

        total_chunks = 0
        for path in input_files:
            log.info("Importing %s", path)
            document_id, chunks_count = import_file(conn, embedder, args, path)
            total_chunks += chunks_count
            log.info("DONE %s: %s chunks", document_id, chunks_count)

        log.info("Imported %s documents, %s chunks into corpus_id=%s", len(input_files), total_chunks, args.corpus_id)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
