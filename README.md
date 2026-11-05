# Superconductivity Literature Pipeline

Research code accompanying **A Domain-Aware Pipeline for Structured Extraction and Retrieval-Augmented Question Answering over arXiv Superconductivity Literature**.

**Ivan Iorsh · Aleksandr Kapitonov · Ivan Filianin · Matvey Lesonen · Nikita Chizhov**  
ITMO University, Saint Petersburg, Russia · New Uzbekistan University, Tashkent, Uzbekistan

The pipeline constructs a thematic arXiv corpus, converts scientific PDFs into structured text, extracts studied materials and superconducting critical temperatures, and supports metadata-aware retrieval and source-grounded question answering. It uses Python, PostgreSQL/pgvector, S3-compatible storage, a multilingual E5 encoder, and a local language model served through Ollama.

## Capabilities

- Harvest superconductivity metadata through OAI-PMH and locate selected PDFs in arXiv bulk TAR archives.
- Recover PDF reading order and formula subscripts/superscripts with PyMuPDF.
- Extract primary materials, superconducting Tc, supporting text, article type, dimensionality, unconventional-superconductivity cues, and Debye-related parameters.
- Store publication attributes in JSONB and index overlapping text chunks with E5 embeddings.
- Combine dense similarity with inferred domain constraints, evidence reranking, and source diversity.
- Inspect sources through a command-line search tool, an English local API, and a React viewer.

## Quickstart

Python 3.11 or newer is required. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
supercond-doctor --profile core
supercond-extract examples/synthetic_mgb2.txt --output results/local/example.jsonl
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

This example runs locally without PostgreSQL, S3 credentials, an embedding model, or Ollama. Its input is an explicitly synthetic software fixture. It verifies that the extractor selects MgB2 and Tc = 39 K rather than the unrelated Debye value; it is not a scientific benchmark.

To process a local PDF:

```bash
supercond-extract /path/to/paper.pdf --output results/local/paper.jsonl
```

The JSONL output contains the software version, input SHA-256, scope-filter outcome, normalized extraction payload, and any PDF warnings.

## Service-backed workflow

Install the required profiles and follow [setup and execution](docs/setup.md):

```bash
python -m pip install -e '.[corpus,rag,api,dev]'
cp configs/environment.example .env
```

Configure PostgreSQL and the source/destination object stores before acquisition. arXiv bulk S3 access is requester-pays; bulk acquisition is a separate operation from the local example.

The workflow is metadata harvesting → TAR lookup → selective PDF transfer → domain extraction → chunk/vector indexing → retrieval → optional generation. The current retriever is dense search with metadata filtering and domain-aware reranking. It does not implement the manuscript's complete four-system BM25/dense/hybrid benchmark.

## Repository guide

| Path | Purpose |
| --- | --- |
| `corpus/` | OAI-PMH harvesting, manifest ingestion, TAR indexing, and selective PDF transfer |
| `supercond_extractor/` | PDF conversion, extraction rules, normalization, chunking, embeddings, retrieval, and storage |
| `orchestrator.py`, `search.py` | Batch extraction/indexing and command-line retrieval |
| `review_api.py`, `web/` | English local inspection API and viewer |
| `rag_api.py`, `import_text_corpus.py` | Original interactive API, structured SQL query paths, and optional generic-document import |
| `sql/`, `compose.yaml`, `configs/` | Clean-install database schema, local PostgreSQL service, and configuration example |
| `tools/` | Environment checks, replay scoring, and expert-aligned median comparison |
| `data/schemas/` | Documented input contracts for annotations and saved predictions |
| `tests/`, `examples/` | Software regression tests and synthetic extraction fixture |
| `provenance/` | Source origins, change records, and file checksums |

Further documentation: [architecture](docs/architecture.md) · [module guide](docs/modules.md) · [data contracts](data/README.md) · [reproducibility scope](docs/reproducibility.md) · [validation](docs/validation.md) · [repository references](docs/repository_references.md) · [publishing](docs/release.md).

## Data and reproducibility

This release distributes the pipeline source and a synthetic software fixture. The curated material annotations, QA evaluation set, historical run outputs, and expert-aligned screening data associated with the manuscript are not included. Corpus PDFs, database/index snapshots, and model weights are also not bundled. Consequently, the release supports implementation inspection and new processing runs; it does not establish reproduction of the manuscript's numerical tables. See [reproducibility scope](docs/reproducibility.md).

Replay scoring utilities accept real annotation/prediction files under explicit contracts. They do not replace missing benchmark data or historical experiment drivers. No manuscript result is represented as a newly executed experiment.

## Development and citation

```bash
python -m pip install --require-hashes -r requirements-review.lock
python -m pip install --no-deps -e .
python -m pytest -q
ruff check .
```

The lock records the Linux/Python 3.12 software-check environment. Model-backed retrieval requires the separate `rag` profile and model weights. CI defines software tests, a PostgreSQL/pgvector contract test, and the frontend build; its actual GitHub status is available after the repository is uploaded.

[CITATION.cff](CITATION.cff) identifies the authors and associated manuscript. Final publication identifiers are omitted until known. A project-wide open-source license has not been granted in this release; see [LICENSE](LICENSE). Dependencies, model weights, source publications, and datasets retain their respective terms.
