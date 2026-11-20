# Reproducibility scope

This is a source release of the superconductivity literature pipeline. Its scientific components cover corpus construction, PDF conversion, material/Tc extraction, structured storage, vector indexing, and metadata-aware dense retrieval. Version 0.3.0 also provides new, declared experiment drivers for four-system retrieval/QA and full-versus-regex extraction. The English inspection interface, local CLI, replay utilities, environment checks, and regression tests are release support.

## What can be executed

| Task | Entry point | Required inputs |
| --- | --- | --- |
| Local text/PDF extraction | `supercond-extract` | A local UTF-8 text file or PDF; a synthetic text fixture is included |
| A fresh corpus harvest | Commands in `corpus/` | arXiv OAI-PMH access, bulk manifest, authorized source S3 access, PostgreSQL and destination storage |
| Publication extraction and indexing | `supercond-process` | Publication records, matching PDF objects, PostgreSQL/pgvector and encoder weights |
| Retrieval and interactive answering | `supercond-search`, `review_api.py` | A populated chunk index, matching encoder, and optionally Ollama |
| New four-system QA evaluation | `supercond-freeze-corpus`, `supercond-qa-run`, `supercond-evaluate` | QA100 annotations, one frozen E5 corpus, the matching query encoder/vectors, fixed Qwen model, and expert judgments |
| New full/regex extraction evaluation | `supercond-extraction-run`, `supercond-evaluate` | Gold59 annotations with primary-set membership, source PDFs/text and expert linkage judgments |
| Replay of extraction/QA metrics | `tools/score_extraction.py`, `tools/score_qa.py` | Actual gold records, saved predictions, retrieved/context text and required expert judgments |
| Median experimental/theory comparison | `tools/screen_materials.py` | Real theoretical values and already expert-aligned experimental observations |

The offline fixture and automated tests validate software behavior only. They do not measure scientific extraction accuracy or question-answering performance.

## Experimental material outside this release

The curated material gold set and subset membership; the QA questions, reference answers and evidence spans; historical baseline/ablation drivers; historical per-record outputs and manual judgments; the fixed corpus/chunk snapshot; original generation prompt and exact model digests; and the independent theory data with expert screening alignment are not distributed here.

The production retriever implements dense vector search, inferred metadata filters, domain-aware reranking and a fallback without mandatory filters. The new benchmark uses a shared snapshot, SQLite BM25, exact cosine, RRF and a separately declared metadata variant. Its tokenizer, fusion, filtering, context and regex choices are documented in [experiments](experiments.md); they are not recovered historical settings. The English inspection prompt in `supercond_extractor/rag/english_prompt.py` and the new comparison prompt in `experiments/generation.py` are not asserted to be the original evaluation prompt. The original `rag_api.py` retains its original interactive generation behavior.

No numerical result from the manuscript is reproduced by this release. An unchanged metric, material identity, PDF version or historical model revision must not be inferred from current defaults.

## Recording a new experiment

Record the code revision; Python/dependency and PostgreSQL/pgvector versions; exact PDF versions and SHA-256 values; corpus inclusion/exclusion decisions; chunk text hashes; encoder name/revision; generator model digest and all options; actual prompts and final contexts; retrieved rankings; raw answers; and expert scoring decisions. Keep the same corpus, prompt and generator configuration when comparing retrieval variants.

The new drivers automate hashes, exact outputs, prompts, model digest checks and safe resumption. Follow [the evaluation instructions](experiments.md). The included replay tools have explicit contracts in [data/README.md](../data/README.md). Confirm their definitions against the intended evaluation protocol before comparing any newly computed metric with published values. In particular, multi-source hit rate differs from source recall, evidence matching depends on actual passed text, and material/Tc linkage requires a separate judgment.

## Runtime verification

Run `supercond-doctor --profile core` for local extraction dependencies. Use `--profile rag` or `--profile api` to check those dependency profiles. Add `--database` only when a local/configured PostgreSQL instance should be contacted.

The preparation checks and their actual limits are recorded in [validation](validation.md). The live database contract test is opt-in locally through `TEST_DATABASE_URL` and configured as a GitHub CI service test. A local test pass does not claim that hosted CI has already run.
