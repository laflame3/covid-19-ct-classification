# Audit Evidence

- Baseline commit: `ff02f2ac2c42`
- Target runtime: Python 3.11 managed by uv
- Positive class: `COVID = 1`
- CI input: synthetic manifest only; no medical data or pretrained weights
- Real-data readiness: **BLOCKED** pending provenance/license and patient/study mapping

Verification commands:

```powershell
uv sync --locked --group dev
uv run python -m compileall -q src tests
uv run ruff check .
uv run pytest -q
uv run covid-ct tests/fixtures/synthetic_manifest.csv
```
