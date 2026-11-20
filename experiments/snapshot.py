"""Freeze one shared chunk corpus as SQLite FTS5 plus a normalized vector array.

Source queries use a read-only repeatable-read PostgreSQL transaction. Text is
stored on disk; vector writes and exact dense searches use bounded batches.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np

from experiments.common import canonical_json, digest_file, finite, nonempty, write_json


SCHEMA = """
CREATE TABLE chunks (
 id INTEGER PRIMARY KEY,
 arxiv_id TEXT NOT NULL,
 chunk_index INTEGER NOT NULL,
 text TEXT NOT NULL,
 metadata TEXT NOT NULL,
 UNIQUE(arxiv_id, chunk_index)
);
CREATE INDEX chunk_sources ON chunks(arxiv_id);
CREATE VIRTUAL TABLE lexical USING fts5(text, tokenize='unicode61 remove_diacritics 0');
"""


def lexical_text(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"</?(?:sub|sup)>", "", text, flags=re.I)


def build_snapshot(rows, count, output, embedding_model, embedding_revision=None, origin=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Snapshot output directory must be empty")
    nonempty(embedding_model, "embedding_model")
    if type(count) is not int or count <= 0:
        raise ValueError("Cannot freeze an empty corpus")
    output.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(output / "chunks.sqlite")
    conn.executescript(SCHEMA)
    vectors = None
    dimensions = None
    seen = 0
    try:
        with conn:
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("Each chunk must be an object")
                source = nonempty(row.get("arxiv_id"), "arxiv_id")
                index = row.get("chunk_index")
                if type(index) is not int or index < 0:
                    raise ValueError("chunk_index must be a nonnegative integer")
                text = nonempty(row.get("text"), "chunk text")
                metadata = row.get("metadata", {})
                if not isinstance(metadata, dict):
                    raise ValueError("Chunk metadata must be an object")
                values = row.get("embedding")
                if not isinstance(values, list) or not values:
                    raise ValueError("Each chunk needs a nonempty embedding array")
                for value in values:
                    finite(value, "embedding component")
                vector = np.asarray(values, dtype=np.float32)
                norm = float(np.linalg.norm(vector))
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Embedding must have a finite nonzero norm")
                if vectors is None:
                    dimensions = len(vector)
                    vectors = np.lib.format.open_memmap(output / "embeddings.npy", mode="w+", dtype=np.float32, shape=(count, dimensions))
                if len(vector) != dimensions or seen >= count:
                    raise ValueError("Mixed embedding dimensions or changing corpus size")
                declared = row.get("embedding_model", embedding_model)
                if declared != embedding_model:
                    raise ValueError("All four systems require a single, shared embedding model")
                metadata.setdefault("arxiv_id", source)
                if metadata["arxiv_id"] != source:
                    raise ValueError("Chunk metadata arxiv_id disagrees with the source ID")
                conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", (seen, source, index, text, canonical_json(metadata)))
                conn.execute("INSERT INTO lexical(rowid, text) VALUES (?, ?)", (seen, lexical_text(text)))
                vectors[seen] = vector / norm
                seen += 1
        if seen != count:
            raise ValueError("Corpus size changed during export")
        vectors.flush()
        conn.execute("INSERT INTO lexical(lexical) VALUES ('optimize')")
        conn.commit()
    finally:
        conn.close()
        if vectors is not None:
            del vectors
    manifest = {
        "format": "supercond-frozen-corpus-v1", "count": count, "dimensions": dimensions,
        "embedding_model": embedding_model, "embedding_revision": embedding_revision,
        "normalized_vectors": True, "origin": origin or {},
        "files": {name: digest_file(output / name) for name in ("chunks.sqlite", "embeddings.npy")},
    }
    write_json(output / "snapshot.json", manifest)
    return manifest


def from_jsonl(path, output, embedding_model, embedding_revision=None):
    path = Path(path)
    before = digest_file(path)
    def records():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    count = sum(1 for _ in records())
    result = build_snapshot(records(), count, output, embedding_model, embedding_revision, {"kind": "jsonl", "sha256": before})
    if digest_file(path) != before:
        (Path(output) / "snapshot.json").unlink()
        raise ValueError("Input changed during snapshot creation; discard the output")
    return result


def from_postgres(output, embedding_revision=None):
    import psycopg2
    conn = psycopg2.connect(os.getenv("DATABASE_URL", ""), connect_timeout=10)
    try:
        conn.set_session(isolation_level="REPEATABLE READ", readonly=True)
        with conn.cursor() as cur:
            cur.execute("SELECT count(*), min(embedding_model), max(embedding_model), min(vector_dims(embedding)), max(vector_dims(embedding)) FROM paper_chunks")
            count, first, last, low, high = cur.fetchone()
            if not count or first != last or low != high:
                raise ValueError("paper_chunks must contain one nonempty, dimensionally consistent encoder snapshot")
            cur.execute("SELECT txid_current_snapshot()::text, version()")
            txid, version = cur.fetchone()
        with conn.cursor(name="evaluation_snapshot") as cur:
            cur.itersize = 500
            cur.execute("SELECT arxiv_id, chunk_index, text, metadata, embedding::text, embedding_model FROM paper_chunks ORDER BY arxiv_id, chunk_index")
            rows = ({"arxiv_id": a, "chunk_index": i, "text": t, "metadata": m, "embedding": json.loads(e), "embedding_model": model} for a, i, t, m, e, model in cur)
            return build_snapshot(rows, count, output, first, embedding_revision, {"kind": "postgresql_repeatable_read", "transaction_snapshot": txid, "server_version": version})
    finally:
        conn.rollback()
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--postgres", action="store_true", help="Use DATABASE_URL or libpq PG* variables; no credentials are recorded")
    source.add_argument("--chunks-jsonl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedding-model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--embedding-revision", help="Record the actual encoder revision used for these vectors")
    args = parser.parse_args()
    result = from_postgres(args.output, args.embedding_revision) if args.postgres else from_jsonl(args.chunks_jsonl, args.output, args.embedding_model, args.embedding_revision)
    print(canonical_json(result))


if __name__ == "__main__":
    main()
