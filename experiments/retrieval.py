"""Four explicitly configured retrieval systems over an identical frozen corpus.

BM25 is SQLite FTS5 BM25 (k1=1.2, b=0.75). Dense search is exact cosine
similarity. Hybrid uses equal-weight reciprocal-rank fusion. hybrid_fields
adds only query-inferred metadata constraints/bonuses to those candidates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sqlite3

import numpy as np

from experiments import SYSTEMS
from experiments.common import digest_file
from experiments.snapshot import lexical_text
from supercond_extractor.rag.materials import normalize_material_for_search
from supercond_extractor.rag.query_parser import parse_query_filters


@dataclass(frozen=True)
class RetrievalConfig:
    candidate_limit: int = 100
    top_k: int = 10
    max_chunks_per_paper: int = 2
    rrf_k: int = 60
    metadata_weight: float = 0.25
    metadata_fallback_min: int = 3

    def validate(self):
        for key in ("candidate_limit", "top_k", "max_chunks_per_paper", "rrf_k", "metadata_fallback_min"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.candidate_limit < self.top_k:
            raise ValueError("candidate_limit must be at least top_k")
        if type(self.metadata_weight) not in (int, float) or not math.isfinite(self.metadata_weight) or not 0 <= self.metadata_weight <= 1:
            raise ValueError("metadata_weight must lie in [0, 1]")


def reciprocal_rank_fusion(*rankings, k=60):
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, (identifier, _) in enumerate(ranking, 1):
            if identifier in seen:
                raise ValueError("A child ranking contains a duplicate chunk")
            seen.add(identifier)
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class FrozenCorpus:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "snapshot.json").read_text())
        if self.manifest.get("format") != "supercond-frozen-corpus-v1":
            raise ValueError("Unknown corpus snapshot format")
        for name in ("chunks.sqlite", "embeddings.npy"):
            if digest_file(self.path / name) != self.manifest["files"].get(name):
                raise ValueError(f"Snapshot checksum mismatch: {name}")
        self.conn = sqlite3.connect((self.path / "chunks.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        self.vectors = np.load(self.path / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        expected = (self.manifest["count"], self.manifest["dimensions"])
        if self.vectors.shape != expected:
            self.close()
            raise ValueError("Snapshot vector shape does not match its manifest")
        count = self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if count != expected[0]:
            self.close()
            raise ValueError("Snapshot SQLite/vector row counts differ")
        self._known = None

    def close(self):
        self.conn.close()

    def known_materials(self):
        if self._known is None:
            self._known = set()
            # Only extracted index metadata is consulted, never question gold.
            for (raw,) in self.conn.execute("SELECT DISTINCT metadata FROM chunks"):
                metadata = json.loads(raw)
                values = metadata.get("material_norm") or metadata.get("material") or []
                if isinstance(values, str):
                    values = [values]
                for value in values:
                    if isinstance(value, str) and value:
                        self._known.add(normalize_material_for_search(value))
        return self._known

    def chunk(self, identifier):
        row = self.conn.execute("SELECT arxiv_id, chunk_index, text, metadata FROM chunks WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            raise ValueError("Unknown chunk ID")
        source, index, text, metadata = row
        return {"arxiv_id": source, "chunk_index": index, "text": text, "metadata": json.loads(metadata)}

    def bm25(self, question, limit):
        terms = sorted(set(re.findall(r"\w+", lexical_text(question), flags=re.UNICODE)))
        if not terms:
            return []
        # Quoted OR terms prevent FTS operators in user text from becoming SQL.
        query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        rows = self.conn.execute("SELECT rowid, bm25(lexical) FROM lexical WHERE lexical MATCH ? ORDER BY bm25(lexical), rowid LIMIT ?", (query, limit)).fetchall()
        return [(identifier, -float(score)) for identifier, score in rows]

    def dense(self, query_vector, limit, batch_size=8192):
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or len(query) != self.vectors.shape[1] or not np.isfinite(query).all():
            raise ValueError("Query embedding has invalid dimensions or components")
        norm = float(np.linalg.norm(query))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Query embedding has zero/invalid norm")
        query = query / norm
        best = []
        # Sorting bounded blocks gives deterministic ID tie breaks, without
        # loading the full embedding matrix or all document text into RAM.
        for start in range(0, len(self.vectors), batch_size):
            scores = self.vectors[start:start + batch_size] @ query
            ids = np.arange(start, start + len(scores))
            order = np.lexsort((ids, -scores))[:limit]
            best.extend((int(ids[i]), float(scores[i])) for i in order)
            best.sort(key=lambda x: (-x[1], x[0]))
            del best[limit:]
        return best


def metadata_checks(metadata, filters):
    checks = []
    if filters.material_norm:
        values = metadata.get("material_norm") or metadata.get("material") or []
        if isinstance(values, str):
            values = [values]
        checks.append(filters.material_norm in {normalize_material_for_search(v) for v in values if isinstance(v, str)})
    for wanted, key in [(filters.dimensionality, "dimensionality"), (filters.paper_type, "type")]:
        if wanted is not None:
            checks.append(metadata.get(key) == wanted)
    if filters.unconventional is not None:
        actual = metadata.get("unconventional")
        checks.append(type(actual) is bool and actual == filters.unconventional)
    tc = metadata.get("tc_K")
    usable = type(tc) in (int, float) and math.isfinite(tc)
    if filters.tc_min is not None:
        checks.append(usable and tc >= filters.tc_min)
    if filters.tc_max is not None:
        checks.append(usable and tc <= filters.tc_max)
    return checks


def retrieve_all(corpus, question, query_vector, config):
    config.validate()
    bm25 = corpus.bm25(question, config.candidate_limit)
    dense = corpus.dense(query_vector, config.candidate_limit)
    hybrid = reciprocal_rank_fusion(bm25, dense, k=config.rrf_k)
    # The inherited parser orders equal-length material candidates stably.
    # Supply a sorted collection so Python's set hash seed cannot break ties.
    filters = parse_query_filters(question, known_material_norms=sorted(corpus.known_materials()))
    cache = {identifier: corpus.chunk(identifier) for identifier, _ in hybrid}
    checks = {identifier: metadata_checks(row["metadata"], filters) for identifier, row in cache.items()}
    matching = [(identifier, score) for identifier, score in hybrid if checks[identifier] and all(checks[identifier])]
    applied = bool(filters.has_filters())
    fallback = applied and len(matching) < config.metadata_fallback_min
    field_pool = matching if applied and not fallback else hybrid
    fields = []
    for identifier, score in field_pool:
        evidence = checks[identifier]
        fraction = sum(evidence) / len(evidence) if evidence else 0.0
        # Relative boost preserves the RRF score scale; no gold attributes enter.
        fields.append((identifier, score * (1 + config.metadata_weight * fraction)))
    fields.sort(key=lambda x: (-x[1], x[0]))
    rankings = {"bm25": bm25, "dense": dense, "hybrid": hybrid, "hybrid_fields": fields}
    result = {}
    for system in SYSTEMS:
        selected = []
        source_counts = {}
        for identifier, score in rankings[system]:
            row = cache.get(identifier) or corpus.chunk(identifier)
            source = row["arxiv_id"]
            if source_counts.get(source, 0) >= config.max_chunks_per_paper:
                continue
            source_counts[source] = source_counts.get(source, 0) + 1
            selected.append({**row, "score": score, "snapshot_chunk_id": identifier})
            if len(selected) >= config.top_k:
                break
        result[system] = {"chunks": selected, "filters": asdict(filters) if system == "hybrid_fields" else {},
                          "used_fallback": fallback if system == "hybrid_fields" else False}
    return result
