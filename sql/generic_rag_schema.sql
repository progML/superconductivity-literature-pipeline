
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

