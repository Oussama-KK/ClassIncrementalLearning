"""Tests for the only task-level metric: overall accuracy."""
import pytest
from evaluation.metrics import accuracy_percent


def test_accuracy_percent():
    assert accuracy_percent(3, 4) == 75.0
    assert accuracy_percent(0, 3) == 0.0
    assert accuracy_percent(4, 4) == 100.0


def test_accuracy_rejects_invalid_counts():
    with pytest.raises(ValueError):
        accuracy_percent(0, 0)
    with pytest.raises(ValueError):
        accuracy_percent(7, 3)
