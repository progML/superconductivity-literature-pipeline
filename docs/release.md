# Updating and publishing the repository

The existing repository is [progML/superconductivity-literature-pipeline](https://github.com/progML/superconductivity-literature-pipeline). The 0.3.0 update was prepared against commit `0aafd33` on `master`. Preserve this first source-release commit and add the evaluation work as a second commit. A patch or update archive changes local files; it does not itself publish to GitHub.

## Repository metadata

Name: `superconductivity-literature-pipeline`

Description:

> Research pipeline for superconductivity literature: corpus construction, material–Tc extraction, and controlled retrieval and QA evaluation with BM25, dense and hybrid search.

Suggested topics: `superconductivity`, `materials-informatics`, `information-extraction`, `rag`, `arxiv`, `pgvector`, `scientific-literature`, `python`, `bm25`, `evaluation`.

The description states implemented capabilities without claiming reproduced historical tables or a particular acceptance/publication status.

## Apply the update with Git

For a fresh checkout, replace `/path/to/second-commit.patch` with the actual downloaded patch path:

```bash
git clone https://github.com/progML/superconductivity-literature-pipeline.git
cd superconductivity-literature-pipeline
git log -1 --oneline
git apply --check /path/to/second-commit.patch
git apply /path/to/second-commit.patch
git diff --stat
git status --short
```

For an existing checkout, first preserve unrelated local work and update with `git pull --ff-only`. The patch is made against the recorded base; if upstream files changed, inspect conflicts instead of forcing an overwrite. Do not apply the patch and copy the update ZIP on top of it: choose one route.

Then run the instructions in [validation](validation.md), inspect the changes, and commit with your own Git identity:

```bash
git add .
git diff --cached --stat
git commit -m "Add controlled retrieval and extraction evaluation"
git push origin master
```

If the repository still has only the original source-release commit, this is the second commit. Branch protection may require pushing a branch and opening a pull request instead. No force push or history replacement is needed.

## Apply the update archive

Extract the update-only ZIP into the existing repository root, replacing the listed changed files and adding new ones. The archive paths are relative to the repository root: `README.md`, `experiments/`, `configs/`, `docs/`, `tests/` and the other supplied paths should sit beside the existing `pyproject.toml`. Retain existing files that are absent from the update. Do not upload the ZIP as the repository's source file.

For browser-only publication, open **Add file → Upload files**, upload the extracted update contents with their paths, and use the commit message above. GitHub currently accepts up to 100 files per upload and 25 MiB per browser-uploaded file. Check that existing paths are replaced at the correct level; do not introduce an extra outer archive directory.

The first browser upload omitted `.gitignore`, `.github/workflows/ci.yml` and `web/.env.example`; this update restores them. Check their presence explicitly. If hidden files are omitted by the file picker, use **Add file → Create new file** with each exact path and its supplied contents, or use Git/GitHub Desktop. The Git route includes these files in the same second commit. Never upload a private `.env`, credentials, model weights, local gold data, `node_modules` or generated test/build output.

After pushing, inspect the main page, file paths and **Actions**. Wait for both the Python/PostgreSQL job and viewer build to pass before reporting hosted CI success. Local software tests do not assert that GitHub-hosted checks already ran. Create a tag/release such as `v0.3.0` only after reviewing the actual uploaded tree and checks.

## Before sending to a scientific reviewer

Source code and software validation are available. Numerical reproducibility still requires the actual QA100, gold59/subset annotations, fixed corpus/vector provenance, model identity, full newly executed outputs and expert judgments. Follow [experiments](experiments.md) and disclose any differences from historical settings. A software-only release must not be described as a regenerated version of the article tables.

The new extraction comparison is full versus regex. It does not implement the other two Table 7 ablations or Table 8 error/rejection evaluation. Keep that scope explicit when describing which tables are supported.

The included LICENSE grants no project-wide open-source license. Select a different license only when the rights holders have chosen the grant. Data, models, dependencies and source publications retain their respective terms. Do not invent publication identifiers or dates.

## Official instructions

- [Upload files](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
- [Add topics](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/classifying-your-repository-with-topics)
- [Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

Upload limits were checked against GitHub documentation on 2026-11-19.
