# Retrieval, QA and extraction evaluation

Version 0.3.0 provides new runnable experiment drivers. They implement an explicit comparison protocol and produce tables from newly saved outputs. They are **not the recovered scripts or outputs that produced the article's original numbers**. Historical BM25/fusion settings, the original prompt, the fixed index and annotations were not supplied with the source release. Defaults below must not be presented as recovered historical settings.

## Inputs and installation

Run commands from the repository root in an activated Python 3.11+ environment. SQLite must include FTS5; normal CPython distributions generally do. For an environment matching the software checks:

```bash
python -m pip install --require-hashes -r requirements-review.lock
python -m pip install --no-deps -e .
```

For new E5 query embeddings, also install the model-backed profile:

```bash
python -m pip install -e '.[evaluation,rag]'
```

`evaluation` alone supports frozen vectors, PostgreSQL export and Ollama HTTP calls; `rag` adds sentence-transformers. The lock is a software-check environment, not the original experiment environment or an E5/PyTorch lock. Archive the resolved model-stack versions for a real run, for example with `python -m pip freeze > results/local/model-environment.txt`.

The authors must supply:

| Input | Required content |
| --- | --- |
| `data/local/qa100.jsonl` | The actual 100 questions, reference answers, six question types, supporting arXiv IDs and 1–3 literal evidence spans per question |
| A populated `paper_chunks` table or exported chunk JSONL | The same selected corpus, chunk text, publication metadata and passage embeddings for all four systems |
| Matching E5 encoder or saved query vectors | `intfloat/multilingual-e5-base`, 768 dimensions for a real run; record the actual weight revision |
| `data/local/gold59.jsonl` | The actual 59 material records, 46 confirmed Tc values, explicit membership of the 33 primary positives and approved formula aliases |
| Gold source documents | Exact PDF versions or the preserved extracted text for the gold records, including extraction markup |
| Independent expert judgments | Groundedness/correctness per newly generated answer and linkage per matching new extraction prediction |

The QA question-type counts are checked against the article: `tc_lookup` 33, `material_property` 20, `source_grounding` 18, `threshold_group` 14, `comparison` 10 and `open_evidence` 5. The real gold driver checks 59/46/33. `--allow-small-fixture` bypasses these dataset-size/composition requirements and labels every result `software_fixture`; it is intended only for software tests. Do not pad, duplicate or invent records to satisfy counts.

Input formats are documented in [data contracts](../data/README.md). Use stable, consistent source IDs throughout the questions, spans, corpus and assets. Do not silently merge PDF versions or strip versions from only one input. Null `tc_gold` means no confirmed gold Tc; it is not zero or a negative example.

## Freeze one shared corpus

Configure `DATABASE_URL` or standard libpq `PG*` variables as in [setup](setup.md). Export the existing index in a read-only, repeatable-read transaction:

```bash
supercond-freeze-corpus --postgres --output data/local/frozen-corpus
```

If the exact encoder revision is known, add `--embedding-revision` with that revision. This flag records the revision used to create the supplied vectors; it does not rebuild them or prove their origin. Do not guess a revision.

Alternatively export JSONL with one chunk per line, containing `arxiv_id`, integer `chunk_index`, `text`, object `metadata`, numeric `embedding` and optionally `embedding_model`:

```bash
supercond-freeze-corpus --chunks-jsonl data/local/chunks.jsonl --embedding-model intfloat/multilingual-e5-base --output data/local/frozen-corpus
```

The snapshot contains `chunks.sqlite`, normalized float32 `embeddings.npy` and `snapshot.json` with their SHA-256 values. Export validates unique `(arxiv_id, chunk_index)` keys, nonempty text, nonzero finite vectors, encoder consistency and a fixed row count. The PostgreSQL export records the transaction snapshot and server version, without connection credentials. A partial export has no valid final manifest and must be discarded before starting in a new empty output directory.

All methods search this exact snapshot. They do not harvest or rechunk a different corpus for each method. Corpus inclusion decisions, PDF provenance, chunking/overlap, extraction version and encoder revision must be retained with the input snapshot. The exporter cannot recover missing historical provenance from vector values. A fresh arXiv harvest is time-dependent and does not establish identity with the article corpus.

The implementation keeps chunk text on disk and reads passage vectors in bounded batches. Exact dense scanning trades speed for a fully specified ranking; no measured full-corpus runtime or resource guarantee is supplied. The material dictionary is cached from extracted index metadata.

## Four retrieval systems

The checked-in [configuration](../configs/evaluation.json) defines these new defaults:

| Setting | Definition |
| --- | --- |
| `bm25` | SQLite FTS5 BM25 with `k1=1.2`, `b=0.75`; `unicode61`, `remove_diacritics=0`; quoted OR query terms; NFKC and sub/sup tag removal for lexical indexing/querying |
| `dense` | Exact cosine ranking over normalized passage/query vectors; E5 uses `passage:` for document embeddings and `query:` for questions |
| `hybrid` | Equal-weight reciprocal rank fusion: sum of `1/(60 + rank)` over BM25 and dense lists, with ranks starting at 1 |
| `hybrid_fields` | The same hybrid candidates plus constraints inferred from the question using the repository's domain parser and extracted index metadata |
| Candidate pool | Up to 100 BM25 and 100 dense chunks; no gold sources, answers, spans or gold material attributes enter ranking |
| Metadata handling | A candidate must satisfy all inferred constraints; use this filtered pool when it has at least 3 chunks, otherwise fall back to the hybrid pool. Score is `RRF * (1 + 0.25 * fraction_of_constraints_satisfied)` |
| Metadata fields | `material_norm`/`material`, `tc_K`, `type`, `dimensionality`, `unconventional`; absent values fail their corresponding constraint |
| Shared selection | At most 10 chunks and at most 2 per publication; deterministic snapshot-ID tie breaks |
| Shared context | Ranked raw passage text with source labels; at most 1,200 characters per chunk and 12,000 characters for the question/source body; the same renderer for every method |

The inherited query parser uses inclusive numeric lower/upper bounds and its declared alias/around-value rules. Metadata come from extraction and can be wrong. The new fields variant does not use the production retriever's separate text-quality reranking or generic-document features. Metadata affect retrieval only; the generator receives the same passage-only context format for all methods. These choices isolate the declared ranking comparison and are not a claim of exact equivalence to the historical evaluation.

The snapshot records SQLite/vector hashes. The run also records a diagnostic audit of gold source coverage and literal span presence in indexed chunks. Missing sources or absent spans remain visible; questions are not dropped to improve scores. Inspect these diagnostics before interpreting a real table.

## Run the fixed Qwen comparison

Start your installed Ollama service and install the exact model tag:

```bash
ollama pull qwen2.5:7b-instruct
ollama list
supercond-qa-run --questions data/local/qa100.jsonl --snapshot data/local/frozen-corpus --config configs/evaluation.json --output results/local/qa100
```

There are exactly 400 successful generation records for a complete real benchmark: 100 questions × 4 systems, with one generation per pair and no answer-repair pass. All systems use `qwen2.5:7b-instruct`, temperature 0, top-p 1, context length 8192, maximum 512 generated tokens, seed 42, the same English prompt and the same JSON answer schema. Only the retrieved content changes. The template is in [generation.py](../experiments/generation.py). Reference answers and evidence annotations are used for later evaluation, never inserted into the generation prompt.

The runner reads the installed model digest and checks it before and after each generation. Use `--expected-model-digest` with a previously recorded digest when repeating a specific model. The tag alone does not identify weights/quantization permanently. Record `ollama --version`, hardware/accelerator configuration and resolved Python/model dependencies alongside a real run. Fixed sampling options do not guarantee identical bytes across inference engines or hardware.

The runner saves:

- `manifest.json`: protocol/configuration, source hashes, snapshot, data hashes, coverage audit, generator digest and runtime identity;
- `query_vectors.npy`: the actual question vectors used;
- `runs.jsonl`: four ranked systems, actual truncated contexts/prompts, full request/response, raw answers, abstentions and null judgments, each bound to a stable run ID and output hash.

By default E5 query embeddings are computed locally with the snapshot's model/revision. To reuse saved embeddings, add `--query-vectors data/local/query_vectors.jsonl`. Each row needs `question_id`, `embedding_model` and numeric `embedding`; also provide matching `embedding_revision` when the snapshot records one. Coverage must be exact. Model names supplied in an external file are declarations, not independent evidence that its vectors were computed correctly.

Malformed/incomplete model output, a changed model digest, invalid vectors or an unverifiable/excessive prompt-token count stops the run. Transport failures are not counted as scientific abstentions. Correct the service problem and repeat the exact command with `--resume` to skip already saved outputs. Inputs, code, configuration and the model must match the previous identity. Edited outputs or a changed code commit require a new output directory. Keep only one process writing a run directory. A damaged partial JSONL line is rejected rather than silently discarded.

## Expert review and metric definitions

Create the review form after the QA run finishes:

```bash
supercond-evaluate review-qa --questions data/local/qa100.jsonl --run-dir results/local/qa100 --output results/local/qa100-review.csv
```

An expert reads the question, reference answer, saved answer and **actual prompt/context**. Fill `grounded` and `answer_correct` with literal `true`/`false`, plus `reviewer` and optionally `notes`. Keep IDs, system names and hashes unchanged. Blank means unreviewed. Record adjudication/disagreement procedures separately if multiple experts participate.

Groundedness asks whether every factual assertion in a non-abstaining answer is supported by the supplied passages, including the material–temperature relationship and physical transition. A citation marker alone is not sufficient. Correctness asks whether the answer solves the question and agrees with the expert reference. For example, an answer may accurately repeat a supported property of a comparison compound while failing to answer the requested compound's question. Such an answer can be grounded and incorrect. A claim that misattributes that comparison value to the requested compound is unsupported. The model does not judge its own groundedness.

```bash
supercond-evaluate score-qa --questions data/local/qa100.jsonl --run-dir results/local/qa100 --judgments results/local/qa100-review.csv --output results/local/qa100-metrics.json
```

The command writes JSON details and a Markdown table beside it. Default scoring stops while any non-abstaining answer lacks a grounding judgment. To inspect retrieval before annotation, omit `--judgments` and add `--allow-pending`; incomplete answer metrics remain null and are visibly marked pending.

| Metric | Executed definition |
| --- | --- |
| Source Recall@k | For each question: relevant distinct source IDs in the first k distinct retrieved sources, divided by all annotated supporting sources; then macro-average across all questions. Distinct sources are ranked by first appearance in the chunk ranking |
| Any-source Hit@k | Fraction of questions with at least one supporting source in the first k distinct sources; reported separately because it differs from recall for multi-source questions |
| MRR | Mean reciprocal rank of the first supporting distinct source in the saved selected ranking, zero when absent |
| Evidence Recall@10 | Mean fraction of annotated spans literally present in the first 10 retrieved chunks, with source identity and whitespace-normalized matching |
| Evidence Hit@10 | Fraction of questions with any annotated span in those chunks; separate from span recall |
| Answer accuracy | Correct answered questions / all questions; abstentions count as incorrect; missing expert correctness labels keep the aggregate null |
| Groundedness | Grounded non-abstaining answers / all non-abstaining answers. No answered questions gives null with denominator zero; missing judgments never imply support |
| Abstention rate | Explicit model abstentions / all questions, without conflating HTTP/format failures with abstention |
| Conditional answer accuracy | Correctness among questions with at least one gold span in the actual final context, with its denominator; JSON also includes per-type/per-question details |

The source/evidence definitions above are explicit portable definitions. The manuscript does not resolve every multi-source/multi-span aggregation detail, so neither variant is silently equated with its historical number. Evidence is checked against actual text after context truncation for the conditional metric, not against text that the model never received. No score is copied from the article.

## Full extractor versus regex on gold59

Each gold row needs an explicit `text_path` or `pdf_path`, resolved relative to `gold59.jsonl`. Alternatively `--documents-dir` looks for `<arxiv_id>.txt` or `.pdf`, replacing `/` in legacy arXiv IDs with `_`. If both files exist, specify which one to use. Use exact source versions and retain hashes. The drivers hash assets and stop on missing or changing files.

```bash
supercond-extraction-run --gold data/local/gold59.jsonl --documents-dir data/local/gold-documents --output results/local/extraction59
supercond-evaluate review-extraction --gold data/local/gold59.jsonl --run-dir results/local/extraction59 --output results/local/extraction59-review.csv
```

Both methods receive the same converted text; no gold material, aliases or Tc is passed into either extractor. The full method calls the existing extraction/normalization modules and their first-page/pressure scope checks. A filtered paper remains in the denominator with an empty prediction. The new regex baseline selects the first formula-like string with at least two valid chemical element tokens; it selects the first explicit `Tc ... K` value, falling back to the first Kelvin value. It does not apply primary-material ranking, temperature-context validation, pressure/scope filtering or material–Tc binding. Only periodic-table symbols are shared with the full extractor. This baseline is declared here; its exact pattern priority is not asserted to be the unknown historical regex implementation.

A complete run saves 118 prediction records plus a manifest. Run IDs, input/source hashes, payloads, chosen evidence and PDF warnings are retained. In the review CSV, fill `link_ok` and `reviewer` for each prediction whose material and numeric temperature match the gold. Judge the new system prediction against the original source, including the exact material and superconducting transition. Existing `gold.link_ok` is **never copied** to new full/regex outputs. Use `notes` to record adjudication and source location.

```bash
supercond-evaluate score-extraction --gold data/local/gold59.jsonl --run-dir results/local/extraction59 --judgments results/local/extraction59-review.csv --tolerance-k 8 --output results/local/extraction59-metrics.json
```

The resulting JSON and Markdown report all 59 materials and the 33 author-designated primary positives separately. Material matching evaluates the **first selected material**, normalizes typography while preserving chemical case/stoichiometry/doping signs, and accepts only explicitly expert-approved aliases. It does not accept an arbitrary comparison compound elsewhere in the prediction list. Tc correctness is `abs(predicted − gold) <= 8 K`; null predictions are wrong for confirmed Tc, and null gold Tc is excluded from Tc/pair denominators. Pair correctness additionally requires the correct material and an affirmative prediction-specific linkage judgment. Known-wrong material/Tc pairs are false without needing a new positive linkage label; otherwise absent judgments leave pair accuracy pending. `--allow-pending` emits this incomplete report explicitly.

`primary_positive` is supplied by the authors before evaluation, not inferred from this extractor's successes. `hard_case` flags, if supplied, produce supplementary diagnostics only. This addition implements **full versus regex**; it does not regenerate the two other Table 7 ablations, the Table 8 hard-case rejection/error taxonomy, or the independent theoretical/experimental screening study.

## Reviewer evidence to retain

Keep the versioned real datasets and provenance, frozen corpus manifest, code commit and file hashes, generation/model environment, complete run ledgers, expert judgment CSVs and calculated reports together. If data cannot be redistributed with source publications, provide a documented access route and source/version manifest adequate for an authorized reviewer. Explain divergences from the historical protocol rather than adjusting defaults to reproduce a reported percentage.

Source inspection and software-test success do not replace a scientific run on the actual annotations. No real QA100/gold59 observations or expert decisions are bundled in this release.

## Technical references

- [SQLite FTS5 tokenizer and BM25 definition](https://www.sqlite.org/fts5.html#the_bm25_function)
- [Reciprocal rank fusion formula and rank constant](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion)
- [Ollama generation endpoint and structured-output format](https://docs.ollama.com/api/generate)
- [Ollama installed model identities](https://docs.ollama.com/api/tags)
- [E5 model card and query/passage prefixes](https://huggingface.co/intfloat/multilingual-e5-base)

These references specify implementation mechanisms. They do not establish which historical options the authors used.
