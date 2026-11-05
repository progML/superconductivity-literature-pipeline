"""Check local dependencies and optionally the configured PostgreSQL schema.

Default checks inspect installed package metadata only. Database access is
performed only when --database is supplied. No credentials are printed.
"""

import argparse
from importlib import metadata
import json
import os
import sys


PROFILES = {
    "core": ["PyMuPDF", "tqdm"],
    "corpus": ["PyMuPDF", "tqdm", "boto3", "psycopg2-binary", "requests"],
    "rag": ["PyMuPDF", "tqdm", "boto3", "psycopg2-binary", "numpy", "sentence-transformers"],
    "api": ["PyMuPDF", "tqdm", "boto3", "psycopg2-binary", "numpy", "sentence-transformers", "fastapi", "uvicorn", "requests"],
}


def check_packages(profile):
    rows = []
    for package in PROFILES[profile]:
        try:
            version = metadata.version(package)
            rows.append({"package": package, "status": "installed", "version": version})
        except metadata.PackageNotFoundError:
            rows.append({"package": package, "status": "missing"})
    return rows


def check_database():
    try:
        import psycopg2
    except ImportError:
        return {"status": "unavailable", "reason": "Install the corpus or rag profile to enable the PostgreSQL check"}
    conn = None
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL", ""), connect_timeout=5)
        with conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            version = cur.fetchone()
            cur.execute("SELECT to_regclass('arxiv_paper'), to_regclass('paper_chunks')")
            tables = cur.fetchone()
            if version is None or any(t is None for t in tables):
                return {"status": "incomplete", "reason": "Apply sql/001_pipeline_schema.sql", "pgvector_installed": version is not None}
            cur.execute("SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'paper_chunks'::regclass AND attname = 'embedding' AND NOT attisdropped")
            vector_type = cur.fetchone()
            if vector_type is None or vector_type[0] != "vector(768)":
                return {"status": "incomplete", "reason": "The supplied E5-base index expects an embedding vector dimension of 768"}
        return {"status": "ready", "pgvector_version": version[0], "embedding_type": vector_type[0]}
    except psycopg2.Error as exc:
        return {"status": "unavailable", "reason": "Database connection or schema check failed", "error_class": type(exc).__name__}
    finally:
        if conn is not None:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="core")
    parser.add_argument("--database", action="store_true", help="Connect using DATABASE_URL or libpq PG* environment variables")
    a = parser.parse_args()
    packages = check_packages(a.profile)
    ok = sys.version_info >= (3, 11) and all(p["status"] == "installed" for p in packages)
    report = {"python": sys.version.split()[0], "python_supported": sys.version_info >= (3, 11), "profile": a.profile, "packages": packages}
    if a.database:
        report["database"] = check_database()
        ok = ok and report["database"]["status"] == "ready"
    report["ready"] = ok
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
