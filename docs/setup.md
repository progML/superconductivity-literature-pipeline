# Setup and execution

Run commands from the repository root with an activated Python 3.11+ virtual environment. The README quickstart is the smallest route and requires only the core package. The following steps describe service-backed operation on data you provide.

## Install and configure

```bash
python -m pip install -e '.[corpus,rag,api,evaluation,dev]'
cp configs/environment.example .env
```

Set PostgreSQL credentials and object-store values in your local `.env`. The Python tools do not load it implicitly. In a POSIX shell, load your own trusted file with:

```bash
set -a
source .env
set +a
```

In Windows PowerShell set the equivalent process environment variables. Keep `.env` private. Source AWS credentials and destination S3 credentials are separate.

## Initialize PostgreSQL

With Docker Compose installed:

```bash
docker compose up -d postgres
```

The service uses PostgreSQL 17 and pgvector 0.8.1. Its SQL initialization runs when the named data volume is first created. For an existing clean instance, use a PostgreSQL client instead:

```bash
psql -v ON_ERROR_STOP=1 -f sql/001_pipeline_schema.sql
psql -v ON_ERROR_STOP=1 -f sql/generic_rag_schema.sql
supercond-doctor --profile corpus --database
```

This is a clean-install schema consolidated from the source query contracts and supplied schema descriptions. It is not an original experiment database dump or a migration for a populated production instance. `paper_chunks.embedding` has dimension 768 for E5-base. A different encoder dimension requires an adjusted schema and rebuilt index. Exact cosine scans are the default; record approximate-index parameters if you add one.

## Build a new corpus

A fresh harvest is time-dependent and does not recreate the manuscript's fixed historical corpus without its snapshot records.

```bash
supercond-oai --polite-sleep 3 --log-file results/local/oai.log
```

The harvester accepts `--pg` or `DATABASE_URL`; otherwise standard libpq `PG*` variables apply. It inserts new records while preserving existing payloads and download states. OAI tombstones without metadata are skipped by the supplied parser. HTTP failure recovery/resumption requires operator handling.

Obtain the bulk PDF manifest and configure authorized source access using the [official arXiv S3 documentation](https://info.arxiv.org/help/bulk_data_s3.html). Access is requester-pays. Streaming a TAR still transfers source archive bytes even when only selected PDF members are retained.

Set `DATABASE_URL` for DSN-based commands, then:

```bash
supercond-manifest --xml /path/to/arXiv_pdf_manifest.xml --pg "$DATABASE_URL" --upsert
supercond-tar-index --dsn "$DATABASE_URL" --request-payer --once
supercond-download --pg "$DATABASE_URL" --src-request-payer requester --dst-bucket "$S3_BUCKET" --dst-endpoint "$S3_ENDPOINT" --dst-prefix "$S3_PREFIX" --concurrency 2 --limit-rows 100 --once
```

`--once` on TAR indexing processes one claimed batch. Repeat it or use the continuous worker for a full manifest. Inspect `--help` before selecting batch and lease settings. The transfer worker reads destination keys from `TIMEWEB_ACCESS_KEY_ID` and `TIMEWEB_SECRET_ACCESS_KEY`, although the endpoint may be any compatible service. Source access uses the AWS credential chain or a named profile.

The transfer queue claims `NEW` rows; errors and `NOT_FOUND` outcomes need inspection before deliberate requeueing. An operational missing result is not proof that a PDF is permanently absent from the source. Do not reset or truncate populated queues casually.

## Extract and index

The batch orchestrator accepts explicit connection arguments:

```bash
supercond-process --what-to-do parser --s3-endpoint "$S3_ENDPOINT" --s3-key "$S3_ACCESS_KEY_ID" --s3-secret "$S3_SECRET_ACCESS_KEY" --s3-bucket "$S3_BUCKET" --s3-prefix "$S3_PREFIX" --pg-host "$PGHOST" --pg-port "$PGPORT" --pg-db "$PGDATABASE" --pg-user "$PGUSER" --pg-password "$PGPASSWORD" --files 1409.3662 0808.2356
```

These arXiv IDs are examples, not included PDF fixtures. Corresponding records and objects must already exist. Without `--files`, the parser iterates the configured prefix. It resets its PDF warning log at startup; preserve that log externally when recording an experiment. Explicit CLI secrets can be visible in process listings on the machine running the command.

For vector indexing use the same connection arguments with `--what-to-do index`, then add:

```text
--chunk-size 1600 --chunk-overlap 250 --embedding-model intfloat/multilingual-e5-base --embedding-device cpu --embedding-batch-size 16
```

The first encoder use downloads model weights unless cached. The supplied E5 wrapper prefixes documents with `passage:` and queries with `query:` and normalizes vectors. Automatic indexing accepts material statuses `done`, `material_family`, and `material_multi_primary`; explicit `--files` bypasses automatic status gating. Record the selected paper list and that choice in an experiment.

CPU operation is supported by these options. This release does not provide measured full-corpus RAM, disk or runtime requirements.

## Search and English interface

```bash
supercond-search "What is the critical temperature of MgB2?" --pg-db "$PGDATABASE" --pg-user "$PGUSER" --pg-password "$PGPASSWORD" --embedding-device cpu
```

For the English local interface:

```bash
ollama pull qwen2.5:7b-instruct
python -m uvicorn review_api:app --host 127.0.0.1 --port 8000
```

Start the Ollama service separately as required by your installation. The inspection API has no authentication and is intended for loopback use. `/docs` describes request fields. `/api/health` checks the database and chunk count; it does not certify model availability or scientific results.

```bash
curl http://127.0.0.1:8000/api/ask -H 'Content-Type: application/json' -d '{"question":"What is the critical temperature of MgB2?","use_llm":false,"include_context":true}'
```

`use_llm=false` skips generation while retaining encoder/database retrieval. The English prompt is versioned in `supercond_extractor/rag/english_prompt.py`. Inspection generation explicitly uses temperature 0, top-p 1, context length 8192 and at most 512 generated tokens. It is not presented as the historical evaluation runner.

For the optional viewer use Node.js 24 or a compatible version accepted by its dependencies:

```bash
cd web
npm ci
npm run dev
```

Copy `web/.env.example` to `web/.env` to customize the API URL. `npm run build` verifies a static production build. Dependencies and generated build output are not versioned.

## Original API and optional text import

`rag_api.py` retains the original interactive API, structured SQL answer paths, legacy prompts, session helpers and generic-document extensions. Its generation/repair behavior differs from the new English interface. If its authentication is enabled, configure `RAG_LOGIN_USER`, `RAG_LOGIN_PASSWORD` and `RAG_AUTH_SECRET` explicitly; no default admin credentials are supplied.

```bash
python -m uvicorn rag_api:app --host 127.0.0.1 --port 8001
supercond-import-text --help
```

Generic text corpora are optional extensions and are not the manuscript's superconductivity evaluation set.

## Controlled experiment drivers

The service-backed inspection commands above are distinct from the four-system comparison. Use [experiments.md](experiments.md) for frozen-corpus export, fixed-model QA100, gold59 full/regex extraction, expert review and calculated tables. The new drivers require the actual annotations and source/index snapshot; the local extraction example cannot supply those inputs.
