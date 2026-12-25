import pytest

from fraud.evaluate import best_threshold, metrics

Y = [0, 0, 1, 0, 1]
SCORES = [0.1, 0.2, 0.6, 0.7, 0.9]


def test_metrics_match_a_hand_worked_example():
    # At 0.5 the last three rows are flagged: two frauds and one genuine payment.
    result = metrics(Y, SCORES, 0.5)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1
    assert result["f1"] == pytest.approx(0.8)
    assert result["false_alarms"] == 1
    assert result["genuine_passed"] == 2


def test_flagging_nothing_gives_zero_precision():
    assert metrics(Y, SCORES, 1.0)["precision"] == 0


def test_best_threshold_has_the_highest_f1():
    # F1 by cut-off: 0.9 -> 0.67, 0.7 -> 0.5, 0.6 -> 0.8, 0.2 -> 0.67, 0.1 -> 0.57
    assert best_threshold(Y, SCORES) == 0.6