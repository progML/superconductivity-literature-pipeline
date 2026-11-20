# Architecture and data flow

The implementation separates source acquisition, domain extraction, and retrieval. PostgreSQL stores the durable interfaces between stages; object storage stores PDF bytes. The English inspection wrapper and replay tools were added for this release.

```mermaid
flowchart TD
    A["arXiv OAI-PMH metadata"] --> B["Thematic publication records"]
    C["arXiv PDF TAR manifest"] --> D["TAR member index"]
    B --> E["Selective PDF transfer"]
    D --> E
    E --> F["PDF object storage"]
    F --> G["PDF text and domain extraction"]
    G --> H["Publication payloads and statuses"]
    H --> I["Eligible text chunks and E5 vectors"]
    F --> I
    I --> J["Dense search, filters and reranking"]
    H --> K["Structured SQL answers"]
    J --> L["Evidence context and local generation"]
```

This diagram describes the supplied production code. The separate [experiment package](experiments.md) freezes its chunk index and compares lexical, dense and two hybrid variants with a common generation interface. These drivers were added in 0.3.0 and are not recovered historical runners.

## Stage contracts

| Stage | Inputs | Outputs | Durable state |
| --- | --- | --- | --- |
| OAI harvesting | OAI-PMH pages and resumption tokens | Category-filtered bibliographic records | `arxiv_paper`, `sync_state` |
| Manifest ingestion | arXiv PDF manifest XML | TAR keys, counts, timestamps and checksums | `pdf_tar_manifest`, `sync_state` |
| TAR indexing | Requester-pays S3 TAR streams | PDF basename to TAR mapping | `pdf_tar_index`; TAR queue states |
| Selective transfer | Claimed publication lookup keys and TAR mappings | Requested PDF objects | Download status on `arxiv_paper` |
| Domain extraction | PDF bytes and stable arXiv identifier | Material, Tc, evidence diagnostics and auxiliary fields | JSONB `arxiv_paper.payload`; `arxiv_processing_status` |
| Vector indexing | Admissible payloads and PDFs | Character chunks, E5 embeddings and copied metadata | `paper_chunks`, `rag_index_status` |
| Open question retrieval | Question embedding and inferred constraints | Ranked source chunks, filter diagnostics and fallback flag | Existing index; no new scientific result is persisted automatically |
| Structured query | Temperature/dimensionality condition | Deterministic material/source list in the original API | Existing publication JSONB |
| Generation | Source-grouped context | Answer with source labels | Returned response; historical run logs must be exported separately |
| Controlled evaluation | Frozen chunks/vectors, annotated questions/materials and expert judgments | New rankings/predictions, review forms and calculated tables | Hash-bound manifests and append-only run ledgers under a chosen output directory |

## Identifier conventions

New arXiv identifiers use `YYMM.NNNN` or `YYMM.NNNNN`. For example, `1409.3662` belongs to month `1409`. Legacy metadata can use `cond-mat/0101234`; its TAR lookup name is `cond-mat0101234`, while the target object name is `pdf/cond-mat_0101234.pdf`. Source PDF versions and corpus dates must be frozen separately for an exact experiment; current object naming is versionless.

Identifier fixes and operational changes are documented in the changelog. Material and temperature selection rules were not tuned to reported metrics.

## State and restart behavior

The three state domains are intentionally distinct:

- Download state uses `arxiv_paper.status`: `NEW`, `DOWNLOADING`, `DONE`, `NOT_FOUND`, `ERROR`.
- TAR indexing uses `pdf_tar_manifest.status`: `NEW`, `PROCESSING`, `DONE`, `FAILED`.
- Extraction and vector indexing use `arxiv_processing_status` and `rag_index_status` respectively.

The acquisition workers use database claims and `SKIP LOCKED`; commits retain progress. A download marked `ERROR` is not automatically retried by the current worker, which claims `NEW` rows. Lease reset applies to stale `DOWNLOADING` rows. Operators must inspect and deliberately requeue failed records. A row marked `NOT_FOUND` is an operational observation, not sufficient proof that a source PDF is permanently absent.

The original index-selection query accepts material status `done`, `material_family`, and `material_multi_primary`. Explicit `--files` indexing bypasses the automatic eligibility query and can index requested records regardless of material status. Record that choice when preparing an experimental snapshot.

## Representation limits

The converter preserves formula indices with lightweight markup, but does not guarantee mathematically faithful OCR or table parsing. Chunk page fields exist in the schema but the current indexer writes null page ranges. Chunk evidence must therefore be located by source text or a separate annotated offset map. Heuristic confidence values are ranking diagnostics, not calibrated probabilities.
