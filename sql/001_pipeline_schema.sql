-- Clean-install schema reconstructed from the supplied Python query contracts.
-- This is release support, not a dump of the historical experimental database.
-- Apply to an empty database; this file is not a production migration.
CREATE EXTENSION IF NOT EXISTS vector;
DO $$ BEGIN
    CREATE TYPE tar_status AS ENUM ('NEW', 'PROCESSING', 'DONE', 'FAILED');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS sync_state (
    source text PRIMARY KEY,
    last_status text,
    last_error text,
    last_run_started_at timestamptz,
    last_run_finished_at timestamptz,
    last_success_at timestamptz,
    last_success_datestamp date,
    last_rows bigint NOT NULL DEFAULT 0,
    total_rows bigint NOT NULL DEFAULT 0,
    note text,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS arxiv_paper (
    arxiv_id text PRIMARY KEY,
    title text,
    categories text,
    id_type text,
    yymm char(4),
    lookup_key text,
    oai_datestamp date,
    is_deleted boolean NOT NULL DEFAULT false,
    payload jsonb NOT NULL DEFAULT '{}'::jsonb,
    status text NOT NULL DEFAULT 'NEW',
    attempts integer NOT NULL DEFAULT 0,
    locked_by text,
    locked_at timestamptz,
    heartbeat_at timestamptz,
    last_error text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS arxiv_paper_lookup ON arxiv_paper(lookup_key);
CREATE INDEX IF NOT EXISTS arxiv_paper_download_queue ON arxiv_paper(status, arxiv_id);
CREATE INDEX IF NOT EXISTS arxiv_paper_payload ON arxiv_paper USING gin(payload);

CREATE TABLE IF NOT EXISTS pdf_tar_manifest (
    tar_key text PRIMARY KEY,
    yymm char(4),
    seq_num integer,
    first_item text,
    last_item text,
    num_items integer,
    size_bytes bigint,
    timestamp_utc timestamptz,
    content_md5sum text,
    md5sum text,
    status tar_status NOT NULL DEFAULT 'NEW',
    worker_id text,
    locked_at timestamptz,
    last_started_at timestamptz,
    last_finished_at timestamptz,
    attempts integer NOT NULL DEFAULT 0,
    num_items_indexed bigint,
    last_error text,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS pdf_tar_manifest_queue ON pdf_tar_manifest(status, tar_key);
CREATE TABLE IF NOT EXISTS pdf_tar_index (
    tar_key text NOT NULL REFERENCES pdf_tar_manifest(tar_key) ON DELETE CASCADE,
    arxiv_id text NOT NULL,
    PRIMARY KEY (tar_key, arxiv_id)
);
CREATE INDEX IF NOT EXISTS pdf_tar_index_lookup ON pdf_tar_index(arxiv_id);

CREATE TABLE IF NOT EXISTS arxiv_processing_status (
    arxiv_id text PRIMARY KEY REFERENCES arxiv_paper(arxiv_id) ON DELETE CASCADE,
    status text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rag_index_status (
    arxiv_id text PRIMARY KEY REFERENCES arxiv_paper(arxiv_id) ON DELETE CASCADE,
    s3_key text,
    status text NOT NULL DEFAULT 'NEW',
    chunks_count integer NOT NULL DEFAULT 0,
    embedding_model text,
    extractor_version text,
    error_message text,
    started_at timestamptz,
    indexed_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS paper_chunks (
    arxiv_id text NOT NULL REFERENCES arxiv_paper(arxiv_id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    text text NOT NULL,
    embedding vector(768) NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    page_from integer,
    page_to integer,
    extractor_version text NOT NULL,
    embedding_model text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (arxiv_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS paper_chunks_metadata ON paper_chunks USING gin(metadata);
-- Exact cosine scans are the clean-install default. Add HNSW only after choosing
-- and recording search parameters; approximate ranking can alter the evaluation.
