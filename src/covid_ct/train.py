"""Synthetic smoke-training workflow."""

from __future__ import annotations

import json
from pathlib import Path

from covid_ct.dataset import synthetic_dataset
from covid_ct.evaluate import evaluate_checkpoint
from covid_ct.model import fit_model, save_checkpoint
from covid_ct.utils import seed_everything


def run_synthetic(config_path: Path, output_dir: Path) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    seed_everything(seed)
    x_train, x_test, y_train, y_test = synthetic_dataset(
        seed=seed,
        n_samples=int(config["n_samples"]),
        n_features=int(config["n_features"]),
        test_fraction=float(config["test_fraction"]),
    )
    model = fit_model(x_train, y_train, seed=seed, max_iter=int(config["max_iter"]))
    checkpoint_path = output_dir / "synthetic_checkpoint.npz"
    save_checkpoint(model, checkpoint_path)
    metrics = evaluate_checkpoint(checkpoint_path, x_test, y_test)
    evidence: dict[str, object] = {
        "data_kind": "synthetic_non_medical",
        "clinical_use": "prohibited",
        "positive_class": {"name": "COVID", "value": 1},
        "seed": seed,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "metrics": metrics,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "synthetic_metrics.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return evidence
