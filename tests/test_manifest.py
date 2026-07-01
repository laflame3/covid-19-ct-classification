from dataclasses import replace
from pathlib import Path

import pytest

from covid_ct.manifest import ManifestError, read_manifest, validate_manifest

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_manifest.csv"


def test_synthetic_manifest_is_valid():
    assert len(read_manifest(FIXTURE)) == 3


@pytest.mark.parametrize("field", ["patient_id", "sha256"])
def test_cross_split_overlap_is_rejected(field):
    rows = read_manifest(FIXTURE)
    rows[1] = replace(rows[1], **{field: getattr(rows[0], field)})
    with pytest.raises(ManifestError, match="overlaps"):
        validate_manifest(rows)


def test_covid_label_is_one():
    rows = read_manifest(FIXTURE)
    assert rows[0].label == 1
