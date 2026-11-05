# Contributing

Keep scientific method changes separate from operational and packaging changes. Describe any changed extraction/ranking rule and record whether it requires a new evaluation. Label synthetic regression fixtures clearly; do not use them as evidence for scientific accuracy.

Install the development/check environment, run `python -m pytest -q` and `ruff check .`, and build the optional viewer with `npm ci` and `npm run build` in `web/`. Database contracts use `TEST_DATABASE_URL`; model-backed runs need real data and weights.

Keep credentials, local datasets, unlicensed PDFs, model weights, dependencies and generated outputs out of source commits. Preserve source versions/hashes, exact prompts, model identities and run outputs for any experiment supporting a publication. CI validates the checks it actually runs and does not certify manuscript reproduction.
