# Repository design references

These primary sources informed the artifact's organization and review workflow. They are design examples, not software dependencies and not evidence that this release reproduces its paper. No external research implementation was copied into the pipeline. The project uses the standard [MIT license template](https://choosealicense.com/licenses/mit/).

| Reference | Publication or authority | Practice adopted here |
| --- | --- | --- |
| [MatSciBERT repository](https://github.com/M3RG-IITD/MatSciBERT) and [paper](https://www.nature.com/articles/s41524-022-00784-w) | npj Computational Materials 8, 102 (2022) | Organize task-specific code and identify the data and model resources needed for each experiment. |
| [BEIR repository](https://github.com/beir-cellar/beir) | NeurIPS 2021 Datasets and Benchmarks | State retrieval methods, dataset formats and evaluation contracts explicitly. |
| [QASPER baseline repository](https://github.com/allenai/qasper-led-baseline) and [paper](https://aclanthology.org/2021.naacl-main.365/) | NAACL 2021 | Treat supporting evidence and answer evaluation as separate artifacts; identify experiment configurations. |
| [Grobid-superconductors](https://github.com/lfoppiano/grobid-superconductors) and [paper](https://doi.org/10.1080/27660400.2022.2153633) | Science and Technology of Advanced Materials: Methods (2023) | Document domain extraction and keep material/property provenance visible. |
| [SuperMat](https://github.com/lfoppiano/SuperMat) and [paper](https://doi.org/10.1080/27660400.2021.1918396) | Science and Technology of Advanced Materials: Methods (2021) | Describe annotation artifacts, transformation utilities, and data access constraints. |
| [PaperQA](https://github.com/Future-House/paper-qa) | Scientific literature question-answering software | Provide a compact entry point and distinguish installation, configuration, source-grounded output and experimental reproduction. |
| [IEEE Access reproducibility instructions](https://ieeeaccess.ieee.org/authors/reproducibility/) | Journal artifact-review guidance | Identify the article, describe the artifact, document the environment and execution, and state the extent of reproducibility. |

Publication venue is a useful indicator of a relevant research setting, not a direct ranking of this article against another. MatSciBERT, BEIR, and QASPER are established examples in the methods covered by the manuscript. SuperMat and Grobid-superconductors are especially close to its application domain.

Implementation documentation also consulted: [arXiv bulk S3 access](https://info.arxiv.org/help/bulk_data_s3.html), [pgvector](https://github.com/pgvector/pgvector), the [multilingual E5-base model card](https://huggingface.co/intfloat/multilingual-e5-base), and [Ollama generate API](https://docs.ollama.com/api/generate).

References were inspected during preparation on 2026-11-05. GitHub default branches are mutable; these links explain design choices and are not frozen dependencies.
