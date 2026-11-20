# Software validation

This record describes source release 0.3.0, prepared against upstream commit `0aafd33a0da134cca97c57d076f6df99e806f506` and checked on 2026-11-19. Fixtures validate software behavior, not scientific accuracy or reproduction of manuscript tables.

| Check | Observed result |
| --- | --- |
| Complete Python suite | 69 passed, 0 failed, 0 skipped; Python 3.12.14 on Linux |
| Live database contracts | Passed against a disposable PostgreSQL 16.2 instance with pgvector 0.6.2, including schema initialization, pipeline persistence, cosine queries, snapshot export and mixed-encoder rejection |
| New experiment coverage | 839/938 executable statements, 89.4%, including CLI subprocesses; statement coverage does not measure scientific validity |
| Model HTTP integration | Passed against an explicitly synthetic local Ollama-protocol server, including all four systems, fixed options, request/response saving, malformed output, transport failure, model identity changes and resumption |
| Extraction scoring | Tested null gold Tc, the inclusive 8 K boundary, primary-object selection, approved aliases and independent prediction-specific linkage labels |
| CLI workflow | Snapshot, QA/extraction execution, review CSVs and pending metrics exercised through real command parsing and file I/O |
| Error lint and compilation | Ruff E9/F63/F7/F82 checks and compileall passed |
| Dependency consistency | Locked review dependencies installed and checked; no incompatible installed requirements reported |
| Minimal installed wheel | Core dependencies only; local extraction/doctor passed outside the source tree and reported version 0.3.0 |
| CLI registration | All 13 installed console entry points return `--help` outside the repository |
| Packaging | Source distribution and wheel built successfully; new experiment modules/configuration included in the appropriate distributions |
| Frontend | Clean `npm ci` and production build passed with Node 24.22.3, npm 11.9.0 and Vite 8.0.10 |
| Metadata/contracts | CFF 1.2 validated; seven JSON Schemas validated; actual synthetic experiment inputs/outputs checked against their contracts |
| Documentation | Repository-local Markdown links checked; new instructions exercised by CLI integration tests |

The full suite also covers the original extraction/PDF pipeline, scope filters, XML/TAR/identifier handling, JSONB storage, chunk progress, API contracts, replay metric denominators and screening logic. One Starlette TestClient/httpx deprecation warning is non-failing. The npm environment emits a proxy-configuration notice; the install and build complete.

The live database used here differs from the configured GitHub/Compose service, PostgreSQL 17 with pgvector 0.8.1. No Docker engine was available for executing that exact image locally. The GitHub workflow restores the previously omitted CI file and configures both database tests; a hosted CI pass is not asserted before upload and execution.

## Repeat the checks

From the repository root in an activated environment:

```bash
python -m pip install --require-hashes -r requirements-review.lock
python -m pip install --no-deps -e .
python -m pytest -q
ruff check .
python -m compileall -q experiments supercond_extractor corpus tools
supercond-doctor --profile core
supercond-extract examples/synthetic_mgb2.txt --output results/local/software-smoke.jsonl
npm --prefix web ci --no-audit --no-fund
npm --prefix web run build
```

Without `TEST_DATABASE_URL`, the two live database tests are explicitly skipped; this is not a database validation pass. To include them, configure that variable for a disposable test database with pgvector available, then run the same pytest command. Tests initialize their clean schema and create/delete synthetic records. The CI service provides such a database. The `pgserver` package used only to provision the local validation instance is not a project runtime dependency.

To repeat optional coverage collection, install `pytest-cov==6.0.0` and run `python -m pytest --cov=experiments --cov-report=term-missing`. The review lock contains the test/runtime check dependencies but not this optional coverage tool. Packaging additionally requires build backends satisfying `pyproject.toml`; the local checks used setuptools 80.9.0 and wheel 0.45.1.

## What was not executed

No real E5 model inference, real Qwen inference, S3/arXiv acquisition, historical experiment replay or scientific QA100/gold59 evaluation was performed. The real annotations, fixed corpus/vector snapshot and expert judgments were not available. A local HTTP fixture is not a Qwen model, and a software fixture is not a scientific benchmark. No answer/extraction percentages from the manuscript were generated or copied as new observations.

The imported-source comparison still covers 34 active modules: 29 retain their executable AST when comments/docstrings are ignored; five retain the previously documented operational fixes. The new `experiments/` modules are identified separately as release additions. No original material/Tc selection rule was changed or fitted to article metrics.

Machine-readable preparation results are in [preparation_checks.json](../provenance/preparation_checks.json); the addition's scope is in [evaluation_addendum.json](../provenance/evaluation_addendum.json). Numerical reviewer readiness remains subject to [data and experiment availability](reproducibility.md).
