# Change log

## Unreleased

Adopted the MIT License for the project source code and aligned Python, viewer and citation metadata and documentation. Third-party components, model weights, publications and datasets retain their respective terms.

## 0.3.0

Added new, explicitly declared evaluation drivers: one frozen corpus shared by BM25, exact dense search, equal-weight RRF hybrid and hybrid with query-inferred metadata; 100-question generation with one fixed Qwen model/options/prompt; and full extraction versus a context-free regex baseline on gold59. Exported runs bind source/configuration/data/model hashes, actual prompts and contexts, raw answers and per-prediction IDs. Resumption rejects changed inputs and edited outputs.

Added expert review CSVs and calculated JSON/Markdown tables. Source recall, any-source hit rate, groundedness denominators, null Tc, first-selected material matching, approved aliases and the 8 K tolerance are explicit. Missing expert grounding/linkage labels remain pending. Real benchmark composition and primary-set counts are checked; fixtures are labeled separately. These are new implementations and do not establish reproduction of the original article tables. No extraction selection rule was changed or fitted to article results.

Restored files absent from the first browser upload: `.gitignore`, the GitHub workflow and `web/.env.example`. Added protocol, second-commit and validation instructions.

## 0.2.0

Prepared the consolidated source release with a concise English README, complete module documentation, explicit data availability and GitHub publication instructions. Removed empty data templates, copied manuscript-result tables and an inactive temperature implementation. No experimental observations or benchmark results were invented.

Fixed a reproducible chunking loop on long unbroken text, reset failed database transactions before recording index failures, and made database-connection errors in the English API return a service error. Added regression tests, a local dependency/schema checker and a versioned English inspection prompt. Local extraction output now records the software version.

## 0.1.0

Consolidated the supplied source snapshots, added packaging and clean-install schema support, documented module contracts, and introduced a local extraction example and English inspection interface. Corrected new arXiv identifier month parsing and legacy S3 category filename recovery; made harvesting database values configurable and removed default credentials from the original API.
