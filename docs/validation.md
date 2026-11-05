# Software validation

This record describes checks on source release 0.2.0. The fixtures and tests validate software behavior, not scientific accuracy or reproduction of manuscript tables.

| Check | Result |
| --- | --- |
| Python unit and contract tests | 38 passed, 1 skipped |
| Skipped test | A live PostgreSQL/pgvector connection was not configured; the test is included in GitHub CI |
| Error lint | Ruff E9, F63, F7 and F82 checks passed |
| Minimal installation and local extraction | Passed with Python 3.12, PyMuPDF 1.26.6 and tqdm 4.70.1 |
| Environment checker | Core dependency profile reports ready without contacting any service |
| CLI registration | All nine installed commands return `--help` |
| Frontend | `npm ci` and production build passed with Node 24.22.1 and Vite 8.0.10 |
| Source distribution and wheel | Both build successfully |
| Citation and data schemas | CFF 1.2 metadata and JSON Schema structures validated |
| Regression fixes | Long unbroken text no longer stalls chunking; failed index transactions are reset; API connection failures return a service error |

Tests cover synthetic text/PDF extraction, scope filtering, identifiers, XML/TAR parsing, JSONB cleaning, chunk behavior, metric denominators, duplicate handling, expert-aligned median logic, and API contracts with mocked services. One Starlette TestClient/httpx deprecation warning was emitted; tests pass.

The imported-source comparison covers 34 active modules: 29 retain their executable AST when comments/docstrings are ignored; five have explicitly documented identifier/configuration, authentication, chunk-progress or transaction-recovery changes. No material or Tc selection rule was tuned to manuscript metrics.

No S3/arXiv bulk acquisition, E5 inference, Ollama generation or historical research experiment was performed during these software checks. The database schema was parsed but the live PostgreSQL/pgvector test was not run locally. The GitHub workflow is configured; its hosted result is available only after upload and execution.

`requirements-review.lock` records the Linux/Python 3.12 check dependencies. It is not the original historical experiment environment and does not include the model-backed RAG stack. Machine-readable preparation metadata is in `provenance/preparation_checks.json`.
