"""Run object-store PDF extraction or vector indexing with per-document status and PDF warnings. Use --files for selected arXiv identifiers.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import argparse
import json
import logging
import time
from pathlib import Path

from supercond_extractor.extractors.filters import (
    contains_pressure,
    first_page_contains_forbidden,
)
from supercond_extractor.normalize import normalize_payload, payload_status
from supercond_extractor.pdf.pdf_error_log import PdfParseErrorWriter
from supercond_extractor.pdf.pdf_parse_errors import (
    PdfTextExtractionError,
    convert_pdf_to_text_with_error_capture,
)
from supercond_extractor.pipeline import extract_payload
from supercond_extractor.storage.postgres_storage import (
    get_pg_conn,
    update_payload,
    update_status,
)
from supercond_extractor.storage.s3_storage import (
    arxiv_id_to_key,
    get_s3_client,
    key_to_arxiv_id,
    list_pdfs,
    load_pdf_bytes,
)

def format_duration_full(seconds):
    """Форматирует длительность  в HH:MM:SS.XX"""

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"


def parse_files_arg(values: list[str] | None) -> list[str] | None:
    """Разбирает значение аргумента --files

    Возвращает:
        None — если флаг --files не передан, тогда обрабатываются все PDF.
        list[str] — если флаг передан. В этом режиме обрабатываются только выбранные arXiv_id.

    Поддерживаются два формата:
        --files 0704.0093 0704.0126
        --files "0704.0093,0704.0126"

    Повторяющиеся ID удаляются с сохранением исходного порядка
    """

    if values is None:
        return None

    result: list[str] = []
    seen: set[str] = set()

    for raw_value in values:
        for item in raw_value.replace(",", " ").split():
            arxiv_id = item.strip()
            if not arxiv_id or arxiv_id in seen:
                continue
            seen.add(arxiv_id)
            result.append(arxiv_id)

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--what-to-do",
        choices=("parser", "index"),
        default="parser",
        help=(
            "parser — пайплайн PDF -> payload "
            "index — RAG-пайплайн PDF -> chunks -> embeddings -> pgvector"
        ),
    )

    # --- S3 ---
    parser.add_argument("--s3-endpoint", required=True)
    parser.add_argument("--s3-key", required=True)
    parser.add_argument("--s3-secret", required=True)
    parser.add_argument("--s3-bucket", required=True)
    parser.add_argument("--s3-prefix", default="pdf/")

    # --- PostgreSQL ---
    parser.add_argument("--pg-host", required=True)
    parser.add_argument("--pg-db", required=True)
    parser.add_argument("--pg-user", required=True)
    parser.add_argument("--pg-password", required=True)
    parser.add_argument("--pg-port", type=int, default=5432)

    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help=(
            "Optional selected arXiv ids."
            "Ex: --files 0704.0093 0704.0126 or --files '0704.0093,0704.0126'."
        ),
    )

    # --- Лог ошибок PDF-парсинга ---
    parser.add_argument("--pdf-error-log", default="pdf_parse_errors.txt")

    # --- RAG index ---
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--chunk-overlap", type=int, default=250)
    parser.add_argument("--embedding-model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--embedding-device", default="cuda")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--extractor-version", default="pymupdf_current")
    parser.add_argument(
        "--include-done",
        action="store_true",
        help=(
            "For --what-to-do index without --files: include papers already marked as DONE. "
            "Explicit --files are always indexed."
        ),
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than 0")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than 0")
    if args.chunk_overlap < 0:
        parser.error("--chunk-overlap must be non-negative")
    if args.chunk_overlap >= args.chunk_size:
        parser.error("--chunk-overlap must be smaller than --chunk-size")
    if args.embedding_batch_size <= 0:
        parser.error("--embedding-batch-size must be greater than 0")

    selected_arxiv_ids = parse_files_arg(args.files)
    if selected_arxiv_ids == []:
        parser.error("--files was provided, but no arXiv ids were specified")

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("orchestrator")

    pdf_error_writer = PdfParseErrorWriter(Path(args.pdf_error_log).resolve())
    pdf_error_writer.reset()
    log.info("PDF parse error log: %s", pdf_error_writer.path)

    s3 = get_s3_client(args.s3_endpoint, args.s3_key, args.s3_secret)
    conn = get_pg_conn(
        args.pg_host,
        args.pg_db,
        args.pg_user,
        args.pg_password,
        args.pg_port,
    )

    if args.what_to_do == "index":

        from supercond_extractor.rag.indexer import RagIndexConfig, run_rag_index

        start_timer = time.perf_counter()
        try:
            run_rag_index(
                conn=conn,
                s3=s3,
                config=RagIndexConfig(
                    s3_bucket=args.s3_bucket,
                    s3_prefix=args.s3_prefix,
                    selected_arxiv_ids=selected_arxiv_ids,
                    limit=args.limit,
                    db_batch_size=args.batch_size,
                    chunk_size=args.chunk_size,
                    chunk_overlap=args.chunk_overlap,
                    embedding_model=args.embedding_model,
                    embedding_device=args.embedding_device,
                    embedding_batch_size=args.embedding_batch_size,
                    extractor_version=args.extractor_version,
                    include_done=args.include_done,
                ),
                pdf_error_writer=pdf_error_writer,
                logger=log,
            )
        finally:
            conn.close()

        end_timer = time.perf_counter()
        log.info("Done")
        log.info("Время выполнения: %s", format_duration_full(end_timer - start_timer))
        return

    buffer = []
    processed = 0

    start_timer = time.perf_counter()

    try:
        if selected_arxiv_ids is None:
            pdf_keys = list_pdfs(s3, args.s3_bucket, args.s3_prefix)
            log.info("Mode: all PDFs from S3 prefix %s", args.s3_prefix)
        else:
            pdf_keys = [
                arxiv_id_to_key(arxiv_id, args.s3_prefix)
                for arxiv_id in selected_arxiv_ids
            ]
            log.info(
                "Mode: selected PDFs (%s): %s",
                len(pdf_keys),
                ", ".join(selected_arxiv_ids),
            )

            if args.limit is not None:
                log.info("--limit is ignored when --files is provided")

        for key in pdf_keys:
            arxiv_id = key_to_arxiv_id(key)

            try:
                log.info("Processing: %s → %s", key, arxiv_id)
                update_status(conn, arxiv_id, "new")

                pdf_bytes = load_pdf_bytes(s3, args.s3_bucket, key)
                text, pdf_parse_errors = convert_pdf_to_text_with_error_capture(pdf_bytes)

                if pdf_parse_errors:
                    pdf_error_writer.write_errors(arxiv_id, pdf_parse_errors)
                    log.warning(
                        "PDF parse warnings: %s (%s unique)",
                        arxiv_id,
                        len(pdf_parse_errors),
                    )

                if first_page_contains_forbidden(text):
                    log.info("FAILED (forbidden): %s", arxiv_id)
                    update_status(conn, arxiv_id, "filtered_firstPage")
                    continue

                if contains_pressure(text):
                    log.info("FAILED (pressure): %s", arxiv_id)
                    update_status(conn, arxiv_id, "filtered_pressure")
                    continue

                payload = normalize_payload(extract_payload(text))
                buffer.append((arxiv_id, json.dumps(payload)))

                if len(buffer) >= args.batch_size:
                    update_payload(conn, buffer)

                    for aid, payload_json in buffer:
                        update_status(conn, aid, payload_status(json.loads(payload_json)))

                    log.info("Updated batch: %s", len(buffer))
                    buffer.clear()

                # Считаются именно тем в --limit что попали в обработку
                processed += 1
                if selected_arxiv_ids is None and args.limit and processed >= args.limit:
                    break

            except PdfTextExtractionError as e:
                pdf_error_writer.write_errors(arxiv_id, e.pdf_parse_errors)

                log.exception("Error processing %s: %s", key, e.original_exception)
                update_status(conn, arxiv_id, "failed")

            except Exception as e:
                pdf_error_writer.write_fatal(arxiv_id, e)

                log.exception("Error processing %s: %s", key, e)
                update_status(conn, arxiv_id, "failed")

        if buffer:
            update_payload(conn, buffer)

            for aid, payload_json in buffer:
                update_status(conn, aid, payload_status(json.loads(payload_json)))

            log.info("Updated final batch: %s", len(buffer))

    finally:
        conn.close()

    end_timer = time.perf_counter()

    log.info("Done")
    log.info("Время выполнения: %s", format_duration_full(end_timer - start_timer))


if __name__ == "__main__":
    main()