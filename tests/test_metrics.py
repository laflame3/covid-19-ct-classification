import pytest

from covid_ct.metrics import binary_metrics


def test_known_binary_metrics_use_covid_as_positive():
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.7, 0.8, 0.9])
    assert metrics["sensitivity_covid"] == 1.0
    assert metrics["specificity"] == 0.5
    assert metrics["precision_covid"] == pytest.approx(2 / 3)


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        binary_metrics([0, 1], [0.1, 1.2])
