import json
from pathlib import Path

from covid_ct.train import run_synthetic


def test_synthetic_pipeline_is_deterministic(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {"seed": 7, "n_samples": 80, "n_features": 4, "test_fraction": 0.25, "max_iter": 100}
        ),
        encoding="utf-8",
    )
    first = run_synthetic(config, tmp_path / "first")
    second = run_synthetic(config, tmp_path / "second")
    assert first == second
    assert first["data_kind"] == "synthetic_non_medical"
    assert first["positive_class"] == {"name": "COVID", "value": 1}
    assert (tmp_path / "first" / "synthetic_checkpoint.npz").exists()
    assert json.loads((tmp_path / "first" / "synthetic_metrics.json").read_text()) == first
