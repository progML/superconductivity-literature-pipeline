# Source origins and release changes

The source combines five author-supplied snapshots: OAI harvesting, manifest ingestion, TAR indexing, selective transfer and the extraction/retrieval application. Archive SHA-256 values, imported module paths and source hashes are recorded in `sources.json`. They identify the supplied snapshots, not an unprovided upstream Git commit.

| Original component | Current location |
| --- | --- |
| `oai_suprcon_sync` | `corpus/oai_suprcon_sync.py` |
| `manifest_parser_sync` | `corpus/manifest_parser_sync.py` |
| `index_manifest_tars` | `corpus/index_manifest_tars.py` |
| `tar_workers_sync` | `corpus/tar_workers_sync.py` |
| Extraction and retrieval application | `supercond_extractor/`, root commands, original API and `web/` |

English module contracts and the module guide document the components. Original internal comments, multilingual query terms and legacy API prompts remain where retaining source semantics matters. The main documentation, inspection interface and frontend presentation are English.

## Documented behavior changes

- OAI database connection values are configurable rather than hardcoded, and new arXiv IDs use their actual leading YYMM month.
- Legacy S3 filenames recover category names with or without a hyphen.
- The original API requires explicit authentication credentials and signing secret when authentication is enabled.
- Chunk splitting ignores a soft boundary when it cannot advance beyond the overlap, fixing an observed infinite loop on long unbroken text.
- Indexing rolls back a failed transaction before persisting its failure status.

The English inspection API, local extraction CLI, environment checker, replay scorers, median-comparison helper, packaging, schema consolidation and tests are release utilities. The English inspection prompt is newly versioned here and is not asserted to be the historical evaluation prompt. These changes do not claim that manuscript metrics were regenerated.

Version 0.3.0 adds `experiments/` and `configs/evaluation.json` as new implementations of the declared evaluation protocol. The BM25 tokenizer, RRF/metadata settings, context limits, JSON answer format, seed and regex details are explicit new defaults. They are not recovered original experiment settings. The original extraction modules and interactive retrieval remain unchanged. `evaluation_addendum.json` records the upstream base commit and the scope of this addition.

## Excluded files

Generated frontend dependencies/builds, IDE state, local environment values and operational logs are excluded. An inactive alternative temperature extractor was omitted from the final source release because the active pipeline does not import it. Empty data templates and transcribed manuscript-result files were removed; scientific data availability is stated explicitly instead.

Source manuscripts are not republished in the code archive. Their identifying hashes remain in `inputs.json`. `source_comparison.json` compares imported Python structures against the received snapshots while ignoring comments and docstrings. `file_checksums.sha256` verifies the final distributed files.
