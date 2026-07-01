# COVID-19 CT Classification — Reproducibility Scaffold

This repository is being converted from a legacy student experiment into a safety-first, reproducible research scaffold. It currently validates dataset manifests, patient/hash split isolation, fixed label semantics (`COVID = 1`), deterministic runtime setup, and binary metrics.

> **Research-only. Not a medical device. Do not use this software for diagnosis, triage, treatment, or clinical decisions.**

## Current status

Real medical-data training is **BLOCKED**. Dataset provenance, license/redistribution rights, ethics/de-identification information, and image-to-patient/study mapping are not established by repository evidence. See [DATA_CARD.md](DATA_CARD.md). Historical performance numbers are retained only as unverified legacy observations in [MODEL_CARD.md](MODEL_CARD.md), not as project claims.

The legacy `code.py` is preserved for history but is not a supported entry point: it has unverified split/label semantics and may not parse correctly. It is intentionally excluded from CI. No history has been rewritten and no bundled image has been used by the new code.

## Setup and validation

```powershell
uv python install 3.11
uv sync --locked --group dev
uv run ruff check .
uv run pytest -q
uv run covid-ct tests/fixtures/synthetic_manifest.csv
```

The manifest schema is an exact CSV header:

```text
image_id,patient_id,study_id,label,split,sha256,source
```

Allowed splits are `train`, `validation`, and `test`. Image IDs must be unique; patient IDs and image hashes may not cross splits. CI runs on Windows and Ubuntu with only generated/synthetic metadata and never downloads medical images or pretrained weights.

## License

Source code is licensed under the repository's [MIT License](LICENSE). That license does **not** establish any rights to the images in `data/`; those legacy files remain blocked pending provenance and redistribution review.
