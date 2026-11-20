# Data availability and input contracts

The source release includes JSON Schemas describing accepted record formats. It does not include the manuscript's curated gold annotations, QA benchmark, historical predictions, expert judgments or screening datasets. The synthetic text under `examples/` is only a software fixture. arXiv PDFs, model weights and database/index snapshots are not bundled.

Place privately staged inputs in `data/local/`, which is ignored by Git. Publish a curated dataset separately only with a defined version, provenance and suitable distribution terms. Preserve source identifiers and hashes so derived data can be traced to its exact inputs.

## Executable experiments added in 0.3.0

See [experiments.md](../docs/experiments.md) for the complete commands, new algorithm defaults, annotation procedure and metric definitions. The following contracts support those drivers; the older replay tools below remain available.

| File | Row contract |
| --- | --- |
| QA100 JSONL | `qa_question.schema.json`; exactly 100 questions with type counts 33/20/18/14/10/5, unique IDs and spans belonging to the declared sources |
| Gold59 JSONL | `extraction_gold.schema.json`; exactly 59 materials, explicit `tc_gold` including nulls, 46 confirmed Tc and 33 explicitly marked `primary_positive` records |
| Chunk export JSONL | `chunk.schema.json`; unique source/chunk keys, raw text, metadata and numeric passage vectors from one encoder |
| Optional query vectors JSONL | `query_embedding.schema.json`; exact question coverage, matching encoder name/dimensions and matching revision when recorded by the corpus |
| QA output JSONL | `qa_run.schema.json` plus run/model/request/output hashes and raw response; review labels are separate CSV files |
| New extraction output JSONL | `extraction_run.schema.json`; raw full/regex predictions with null linkage judgments and stable output identities |

`text_path` or `pdf_path` on a gold record selects the exact source asset relative to the annotation file. `--documents-dir` is an alternative naming convention. Retain converter text markup when using `.txt` assets. Approved `aliases` define explicit chemical equivalence; `primary_positive` and optional `hard_case` flags must come from annotation, before viewing the new system's successes. An old `gold.link_ok` describes a historical annotation and is never reused for a new prediction.

The following single row illustrates the **format only** with an explicitly synthetic identifier; it is not a gold dataset:

```json
{"record_id":"synthetic-format-only","arxiv_id":"synthetic-source","material_gold":"MgB2","aliases":["MgB₂"],"tc_gold":39,"primary_positive":true,"text_path":"documents/synthetic.txt","notes":"Synthetic format illustration, not an observation"}
```

New review CSVs bind `run_id`/`prediction_id`, `system` and `output_sha256`. Only fill the expert judgment fields, `reviewer` and `notes`; the scorer rejects stale/foreign output hashes, duplicate identifiers and filled judgments without a reviewer ID. A missing judgment is pending, never a favorable default. The 59-record evaluator excludes null gold Tc from Tc/pair denominators and reports the primary subset separately.

## Extraction replay

`schemas/extraction_gold.schema.json` describes material records including a stable `record_id`, `arxiv_id`, `material_gold`, `tc_gold`, optional historical `link_ok` and notes. Aliases and subset membership can be recorded explicitly. Null gold Tc represents unavailable confirmed temperature.

`schemas/extraction_prediction.schema.json` describes saved predictions. The positive-subset scorer requires finite gold Tc and explicit `material_ok` and `link_ok` boolean expert judgments. Numerical Tc correctness uses an absolute tolerance supplied by `--tolerance-k`; its default is 8 K, matching the stated manuscript tolerance. Pair correctness additionally requires both expert judgments. The utility does not infer chemical equivalence from formula spelling or generate an ablation prediction.

```bash
python -m tools.score_extraction --gold /path/to/positive_gold.jsonl --predictions /path/to/predictions.jsonl --tolerance-k 8 --output results/local/extraction_metrics.json
```

This scorer does not implement the manuscript's hard-case taxonomy evaluation or certify equivalence to its historical scoring script.

## Question-answering replay

`schemas/qa_question.schema.json` defines `question_id`, question text, reference answer, question type, supporting arXiv identifiers and one to three literal supporting spans. Each span identifies its source. Tie optional offsets to a text/PDF hash and converter version.

`schemas/qa_run.schema.json` defines ranked `retrieved_chunks`, actual `context_chunks` after cleaning/truncation, answer text, explicit abstention, and optional boolean correctness/grounding judgments. Chunks carry source ID, chunk ordinal and text. Record the text actually passed to the generator; a full pre-truncation chunk cannot stand in for its shortened context.

The scorer requires complete question coverage for each submitted system and rejects duplicate/unknown IDs. It reports macro source recall and any-source hit rate at 1 and 5; MRR ranks distinct source IDs by first appearance. Evidence recall measures the fraction of annotated spans contained in the first ten retrieved chunks after whitespace normalization, and an any-span hit rate is also reported. No automatic formula or punctuation normalization is assumed.

Answer correctness and groundedness are expert judgments. Abstention counts as incorrect for overall answer accuracy. Missing judgments produce null aggregate metrics and explicit missing counts. Groundedness uses non-abstaining answers. Conditional answer accuracy uses questions with at least one gold span present in the actual final context, and reports its denominator. A grounded answer can still be wrong about the material or physical transition.

```bash
python -m tools.score_qa --benchmark /path/to/questions.jsonl --runs /path/to/runs.jsonl --output results/local/qa_metrics.json
```

These are documented replay definitions, not a claim that the missing historical evaluator used identical rules.

## Expert-aligned screening

The theory CSV requires unique nonempty `material_id` and finite nonnegative `tc_theory_K`. The experimental CSV requires already aligned `material_id`, finite nonnegative `tc_K`, and `source_arxiv_id` per observation. Preserve theory provenance and expert alignment decisions alongside these inputs.

The utility rejects exact duplicate `(material_id, source_arxiv_id, tc_K)` rows, calculates the median over accepted observations for each shared material, and selects candidates using strict `median(experiment) > theory`. It reports unmatched materials and source IDs. Authors must define observation granularity and duplicate treatment consistently with their study.

```bash
python -m tools.screen_materials --theory /path/to/theory.csv --experiment /path/to/experiment.csv --output results/local/screening.json
```

The helper does not perform expert chemical alignment, verify the theoretical reference, or establish unconventional superconductivity. No historical candidate list is supplied.
