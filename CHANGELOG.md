# Change log

## 0.2.0

Prepared the consolidated source release with a concise English README, complete module documentation, explicit data availability and GitHub publication instructions. Removed empty data templates, copied manuscript-result tables and an inactive temperature implementation. No experimental observations or benchmark results were invented.

Fixed a reproducible chunking loop on long unbroken text, reset failed database transactions before recording index failures, and made database-connection errors in the English API return a service error. Added regression tests, a local dependency/schema checker and a versioned English inspection prompt. Local extraction output now records the software version.

## 0.1.0

Consolidated the supplied source snapshots, added packaging and clean-install schema support, documented module contracts, and introduced a local extraction example and English inspection interface. Corrected new arXiv identifier month parsing and legacy S3 category filename recovery; made harvesting database values configurable and removed default credentials from the original API.
