# Publishing the source repository

## Repository metadata

Name: `superconductivity-literature-pipeline`

Description:

> Research code for arXiv superconductivity corpus construction, domain-aware material and critical-temperature extraction, and metadata-aware retrieval-augmented question answering.

Suggested topics: `superconductivity`, `materials-informatics`, `information-extraction`, `rag`, `arxiv`, `pgvector`, `scientific-literature`, `python`.

The description states implementation capabilities without claiming a reproduced benchmark or a particular acceptance/publication status.

## Browser upload

1. Open [GitHub's new repository form](https://github.com/new), choose the intended owner, and enter the name and description.
2. Select Public when the reviewer should be able to open the URL without an invitation. Keep the README, .gitignore and license initialization options off; this package already contains the intended source files and notices.
3. Create the repository and select **uploading an existing file**, or **Add file → Upload files** in an existing repository.
4. Extract the delivery ZIP. Open the inner `superconductivity-literature-pipeline` directory and upload its contents at repository root, preserving subdirectories. Include `.github`, `.gitignore` and `web/.env.example`. Do not include your own `.env`, virtual environment, node_modules, generated builds or local datasets.
5. Review the file paths. `README.md`, `pyproject.toml`, `corpus/`, `supercond_extractor/`, `docs/` and `web/` should be directly at repository root. Commit with `Initial research source release`.
6. Inspect the main page and **Actions**. The README should render automatically. Wait for the Python/PostgreSQL checks and viewer build to complete before claiming hosted checks have passed. Investigate any failed job rather than treating the workflow file as proof of success.
7. Edit **About** to set the description and topics. If a stable version link is needed, create a release tagged `v0.2.0` after reviewing its checks.

GitHub's browser uploader accepts at most 100 files per operation and 25 MiB per file. If you add local files beyond the delivered package, check the new count or use multiple uploads/Git.

## Scope and licensing

The repository publishes source code. Its data-availability statement remains part of the release. Curated annotations, the original QA benchmark and historical run outputs are not distributed; uploading source does not create them or establish reproduction of manuscript tables.

The included LICENSE grants no project-wide open-source license. Do not select an additional GitHub license template unless that license has been chosen by the rights holders. Replace the notice only when the intended grant is known. Do not insert a DOI, publication date or repository owner inferred from context.

## Official instructions

- [Create a repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)
- [Upload files](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
- [Add topics](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/classifying-your-repository-with-topics)
- [Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

The form labels and limits above were checked against GitHub documentation on 2026-11-05.
