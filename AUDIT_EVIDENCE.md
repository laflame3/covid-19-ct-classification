# Audit Evidence

- Baseline commit: `ff02f2ac2c42`
- Target runtime: Python 3.11 managed by uv
- Positive class: `COVID = 1`
- CI input: synthetic manifest and generated non-medical tabular features only
- P1 software evidence: deterministic CPU train/checkpoint/evaluate smoke workflow
- Output evidence: numeric `.npz` checkpoint plus machine-readable metrics JSON
- Real-data readiness: **BLOCKED** pending provenance/license and patient/study mapping

Verification commands:

```powershell
uv sync --locked --group dev
uv run python -m compileall -q src tests
uv run ruff check .
uv run pytest -q
uv run covid-ct validate-manifest tests/fixtures/synthetic_manifest.csv
uv run covid-ct synthetic-smoke --output artifacts/synthetic-smoke
```

Smoke metrics include sensitivity, specificity, ROC-AUC, PR-AUC, and Brier score with `COVID = 1`. They are pipeline tests, not clinical or imaging claims.
