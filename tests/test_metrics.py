"""Metric checks against hand-calculated examples. Run: python -m pytest -q"""
import math

from src.metrics import bias, wmae


def test_wmae_equal_weights_is_mae():
    # errors 5, 1, 0 -> MAE = 2
    assert math.isclose(wmae([50, 1, 50], [55, 2, 50], [1, 1, 1]), 2.0)


def test_wmae_weights_shift_the_score():
    # error 10 on a weight-3 series and 0 on a weight-1 series -> (3*10 + 1*0) / 4 = 7.5
    assert math.isclose(wmae([100, 20], [110, 20], [3, 1]), 7.5)


def test_bias_sign():
    assert bias([100], [110]) > 0 and bias([100], [90]) < 0


def test_perfect_forecast():
    assert wmae([3, 4], [3, 4], [2, 5]) == 0 and bias([3, 4], [3, 4]) == 0
