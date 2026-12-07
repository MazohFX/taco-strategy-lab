import pandas as pd
from makro_seasonality import binom_p_two_sided, season_bias, combine, window_markers
from datetime import date


def test_binom():
    assert abs(binom_p_two_sided(5, 10) - 1.0) < 1e-9
    assert binom_p_two_sided(15, 15) < 0.001
    assert binom_p_two_sided(0, 0) is None


def test_bias():
    assert season_bias(pd.Series([1, 2, 3, -1, 2, 1, 2, 3, 1, -2]))["label"] == "LONG"
    assert season_bias(pd.Series([-1, -2, -3, 1, -2, -1, -2]))["label"] == "SHORT"
    assert season_bias(pd.Series([1, -1, 1, -1, 1, -1]))["label"] == "NEUTRAL"
    assert season_bias(pd.Series([1, 2]))["label"] == "n/a"


def test_combine():
    assert combine("LONG", "LONG")["state"] == "einig"
    assert combine("LONG", "SHORT")["state"] == "konflikt"
    assert combine("GEMISCHT", "SHORT")["state"] == "nur_saison"
    assert combine("NEUTRAL", "n/a")["state"] == "neutral"


def test_window_year_end():
    a, b = window_markers(date(2026, 12, 20), 28)
    assert (a.month, a.day, b.month, b.day) == (12, 20, 1, 17)
