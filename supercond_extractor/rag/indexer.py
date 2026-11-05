"""Select eligible publication payloads, re-extract PDF text, build chunks and embeddings, and persist a replacement index per paper.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import json
import logging
from dataclasses import dataclass
from typing import Any

from supercond_extractor.pdf.pdf_error_log import PdfParseErrorWriter
from supercond_extractor.pdf.pdf_parse_errors import (
    PdfTextExtractionError,
    convert_pdf_to_text_with_error_capture,
)
from supercond_extractor.rag.chunker import clean_text_for_rag, split_text_into_chunks
from supercond_extractor.rag.materials import build_material_search_metadata
from supercond_extractor.rag.embeddings import EmbeddingConfig, TextEmbedder, vector_to_pg
from supercond_extractor.storage.rag_storage import (
    ChunkRow,
    fetch_papers_for_rag_index,
    mark_rag_status_done,
    mark_rag_status_failed,
    replace_paper_chunks,
    upsert_rag_status_processing,
)
from supercond_extractor.storage.s3_storage import arxiv_id_to_key, load_pdf_bytes


@dataclass(frozen=True)
class RagIndexConfig:
    s3_bucket: str
    s3_prefix: str
    selected_arxiv_ids: list[str] | None
    limit: int | None
    db_batch_size: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    embedding_device: str
    embedding_batch_size: int
    extractor_version: str
    include_done: bool = False


def _clean_json_value(value: Any) -> Any:
    """Удаляет NUL-символы из значений, которые попадут в JSONB metadata."""

    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_clean_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _clean_json_value(item) for key, item in value.items()}
    return value


def _build_chunk_metadata(paper: dict[str, Any]) -> dict[str, Any]:
    payload = paper.get("payload") or {}
    material = payload.get("material")
    material_plain, material_norm = build_material_search_metadata(material)

    # material хранится в исходном HTML-виде для красивого вывода, а
    # material_plain/material_norm нужны для поиска по обычному запросу пользователя.
    metadata = {
        "title": paper.get("title"),
        "categories": paper.get("categories"),
        "tc_K": payload.get("tc_K"),
        "type": payload.get("type"),
        "material": material,
        "material_plain": material_plain,
        "material_norm": material_norm,
        "dimensionality": payload.get("dimensionality"),
        "unconventional": payload.get("unconventional"),
        "debye_frequency": payload.get("debye_frequency"),
        "material_status": payload.get("material_status"),
    }
    return _clean_json_value(metadata)


def _make_chunk_rows(
    *,
    paper: dict[str, Any],
    chunks: list[str],
    embeddings,
    extractor_version: str,
    embedding_model: str,
) -> list[ChunkRow]:
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunks/embeddings count mismatch: chunks={len(chunks)}, embeddings={len(embeddings)}"
        )

    arxiv_id = paper["arxiv_id"]
    base_metadata = _build_chunk_metadata(paper)

    rows: list[ChunkRow] = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        metadata = {
            **base_metadata,
            "arxiv_id": arxiv_id,
            "chunk_index": idx,
        }
        rows.append(
            (
                arxiv_id,
                idx,
                chunk,
                vector_to_pg(embedding),
                json.dumps(metadata, ensure_ascii=False),
                None,
                None,
                extractor_version,
                embedding_model,
            )
        )

    return rows


def run_rag_index(
    *,
    conn,
    s3,
    config: RagIndexConfig,
    pdf_error_writer: PdfParseErrorWriter | None = None,
    logger: logging.Logger | None = None,
) -> None:
    """Строит RAG-индекс: S3 PDF -> text -> chunks -> embeddings -> pgvector."""

    log = logger or logging.getLogger("rag_index")

    papers = fetch_papers_for_rag_index(
        conn=conn,
        selected_arxiv_ids=config.selected_arxiv_ids,
        limit=config.limit,
        include_done=config.include_done,
    )

    log.info("RAG index mode: selected papers = %s", len(papers))
    if not papers:
        log.warning("No papers selected for RAG indexing")
        return

    embedder = TextEmbedder(
        EmbeddingConfig(
            model_name=config.embedding_model,
            device=config.embedding_device,
            batch_size=config.embedding_batch_size,
        )
    )

    done_count = 0
    failed_count = 0

    for paper in papers:
        arxiv_id = paper["arxiv_id"]
        s3_key = arxiv_id_to_key(arxiv_id, config.s3_prefix)

        try:
            log.info("RAG indexing: %s -> %s", arxiv_id, s3_key)
            upsert_rag_status_processing(
                conn=conn,
                arxiv_id=arxiv_id,
                s3_key=s3_key,
                embedding_model=config.embedding_model,
                extractor_version=config.extractor_version,
            )

            pdf_bytes = load_pdf_bytes(s3, config.s3_bucket, s3_key)
            text, pdf_parse_errors = convert_pdf_to_text_with_error_capture(pdf_bytes)

            text = clean_text_for_rag(text)

            if not text or not text.strip():
                raise ValueError("PDF text extraction returned empty text")

            if pdf_parse_errors and pdf_error_writer is not None:
                pdf_error_writer.write_errors(arxiv_id, pdf_parse_errors)

            chunks = split_text_into_chunks(
                text,
                chunk_size=config.chunk_size,
                overlap=config.chunk_overlap,
            )
            if not chunks:
                raise ValueError("PDF text was extracted, but no chunks were produced")

            log.info("Chunks: %s -> %s", arxiv_id, len(chunks))
            embeddings = embedder.encode_passages(chunks)

            rows = _make_chunk_rows(
                paper=paper,
                chunks=chunks,
                embeddings=embeddings,
                extractor_version=config.extractor_version,
                embedding_model=config.embedding_model,
            )
            replace_paper_chunks(
                conn=conn,
                arxiv_id=arxiv_id,
                rows=rows,
                page_size=config.db_batch_size,
            )
            mark_rag_status_done(conn, arxiv_id, len(chunks))

            done_count += 1
            log.info("RAG DONE: %s (%s chunks)", arxiv_id, len(chunks))

        except PdfTextExtractionError as exc:
            conn.rollback()
            failed_count += 1
            if pdf_error_writer is not None:
                pdf_error_writer.write_errors(arxiv_id, exc.pdf_parse_errors)
            log.exception("RAG FAILED PDF extraction: %s: %s", arxiv_id, exc.original_exception)
            mark_rag_status_failed(conn, arxiv_id, str(exc.original_exception))

        except Exception as exc:
            conn.rollback()
            failed_count += 1
            if pdf_error_writer is not None:
                pdf_error_writer.write_fatal(arxiv_id, exc)
            log.exception("RAG FAILED: %s: %s", arxiv_id, exc)
            mark_rag_status_failed(conn, arxiv_id, f"{type(exc).__name__}: {exc}")

    log.info("RAG index finished: done=%s failed=%s total=%s", done_count, failed_count, len(papers))
