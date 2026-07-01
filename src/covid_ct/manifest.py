"""Manifest schema and split leakage checks."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from covid_ct import COVID_LABEL, NON_COVID_LABEL

REQUIRED_FIELDS = ("image_id", "patient_id", "study_id", "label", "split", "sha256", "source")
ALLOWED_SPLITS = frozenset({"train", "validation", "test"})


class ManifestError(ValueError):
    """Raised when a manifest cannot support a leakage-safe experiment."""


@dataclass(frozen=True)
class ManifestRow:
    image_id: str
    patient_id: str
    study_id: str
    label: int
    split: str
    sha256: str
    source: str


def read_manifest(path: str | Path) -> list[ManifestRow]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REQUIRED_FIELDS:
            raise ManifestError(f"expected columns in this order: {', '.join(REQUIRED_FIELDS)}")
        rows = [ManifestRow(**{**row, "label": int(row["label"])}) for row in reader]
    validate_manifest(rows)
    return rows


def validate_manifest(rows: list[ManifestRow]) -> None:
    if not rows:
        raise ManifestError("manifest is empty")
    for index, row in enumerate(rows, start=2):
        if not all((row.image_id, row.patient_id, row.study_id, row.sha256, row.source)):
            raise ManifestError(f"row {index}: identifiers, hash, and source must be non-empty")
        if row.label not in {NON_COVID_LABEL, COVID_LABEL}:
            raise ManifestError(f"row {index}: label must be 0 (non-COVID) or 1 (COVID)")
        if row.split not in ALLOWED_SPLITS:
            raise ManifestError(f"row {index}: invalid split {row.split!r}")
        if len(row.sha256) != 64 or any(c not in "0123456789abcdef" for c in row.sha256):
            raise ManifestError(f"row {index}: sha256 must be 64 lowercase hex characters")
    _ensure_unique(rows, "image_id")
    _ensure_group_isolation(rows, "patient_id")
    _ensure_group_isolation(rows, "sha256")


def _ensure_unique(rows: list[ManifestRow], field: str) -> None:
    values = [getattr(row, field) for row in rows]
    if len(values) != len(set(values)):
        raise ManifestError(f"duplicate {field} detected")


def _ensure_group_isolation(rows: list[ManifestRow], field: str) -> None:
    seen: dict[str, str] = {}
    for row in rows:
        value = getattr(row, field)
        previous = seen.setdefault(value, row.split)
        if previous != row.split:
            raise ManifestError(f"{field} {value!r} overlaps {previous} and {row.split}")
