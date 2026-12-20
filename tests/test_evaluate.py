"""Unit tests for the metric helpers in src/brushmind/evaluate.py."""
import numpy as np
import pytest

from src.brushmind.evaluate import (
    bootstrap_macro_f1_ci,
    compute_metrics,
    majority_baseline,
)

CLASSES = ["a", "b", "c"]


def test_perfect_predictions_score_one():
    y = np.array([0, 1, 2, 0, 1, 2])
    metrics = compute_metrics(y, y, CLASSES)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_confusion_matrix_rows_are_true_classes():
    y_true = np.array([0, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 2])  # one 'a' is predicted as 'b'
    matrix = compute_metrics(y_true, y_pred, CLASSES)["confusion_matrix"]
    assert matrix[0] == [1, 1, 0]
    assert sum(sum(row) for row in matrix) == 4


def test_majority_baseline():
    assert majority_baseline([0, 0, 0, 1, 2]) == pytest.approx(0.6)


def test_bootstrap_interval_is_ordered_and_reproducible():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 3, size=60)
    y_pred = np.where(rng.random(60) < 0.6, y_true, rng.integers(0, 3, size=60))
    low, high = bootstrap_macro_f1_ci(y_true, y_pred, n_boot=200)
    assert 0.0 <= low <= high <= 1.0
    assert (low, high) == bootstrap_macro_f1_ci(y_true, y_pred, n_boot=200)