"""Tests for the Phase 1 indicators and patterns (Awesome Oscillator, Heikin-Ashi,
Parabolic SAR, Bollinger squeeze, candlestick patterns, W-bottom, RSI head-and-shoulders)."""

import numpy as np
import pandas as pd
import pytest

from psx_predictor.features.technical import (
    compute_all_technical_features,
    compute_awesome_oscillator,
    compute_bollinger_bands,
    compute_bollinger_squeeze,
    compute_bollinger_w_bottom,
    compute_candlestick_patterns,
    compute_heikin_ashi,
    compute_parabolic_sar,
    compute_rsi_head_shoulders,
)
from psx_predictor.models.split import DEFAULT_TECHNICAL_FEATURES

NEW_FEATURES = [
    "ao_pct",
    "ao_saucer",
    "ha_trend",
    "ha_streak",
    "ha_strength",
    "psar_dir",
    "price_to_psar",
    "bb_bw_rank_126",
    "bb_squeeze",
    "cdl_hammer",
    "cdl_hanging_man",
    "cdl_inverted_hammer",
    "cdl_shooting_star",
    "bb_w_bottom",
    "rsi_hs",
]


def _random_bars(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.01, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {
            "symbol": "TEST",
            "trade_date": pd.bdate_range("2022-01-03", periods=n).date,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "adjusted_close": c,
            "volume": rng.integers(100_000, 1_000_000, n).astype(float),
        }
    )


def test_new_features_are_built_and_given_to_models() -> None:
    feats = compute_all_technical_features(_random_bars())
    for col in NEW_FEATURES:
        assert col in feats.columns, col
        assert col in DEFAULT_TECHNICAL_FEATURES, col
        assert feats[col].iloc[-100:].notna().all(), col


def test_new_features_never_look_ahead() -> None:
    bars = _random_bars()
    full = compute_all_technical_features(bars)
    part = compute_all_technical_features(bars.iloc[:450])
    for col in [*NEW_FEATURES, "ao", "psar", "ha_open", "ha_close"]:
        np.testing.assert_allclose(
            full[col].iloc[:450].to_numpy(), part[col].to_numpy(), equal_nan=True, err_msg=col
        )


def test_awesome_oscillator_is_positive_in_an_uptrend() -> None:
    x = pd.Series(np.linspace(100, 200, 80))
    ao = compute_awesome_oscillator(x * 1.01, x * 0.99, x)
    assert ao["ao"].iloc[:33].isna().all()
    assert (ao["ao"].iloc[33:] > 0).all()
    assert (ao["ao_pct"].iloc[33:] > 0).all()


def test_heikin_ashi_formula_and_streak() -> None:
    c = pd.Series([10.0, 11.0, 12.0, 13.0, 12.0])
    o = c - 0.5
    ha = compute_heikin_ashi(o, c + 0.2, o - 0.2, c)
    assert ha["ha_close"].iloc[1] == pytest.approx((10.5 + 11.2 + 10.3 + 11.0) / 4)
    assert ha["ha_open"].iloc[1] == pytest.approx(
        (ha["ha_open"].iloc[0] + ha["ha_close"].iloc[0]) / 2
    )
    assert list(ha["ha_streak"].iloc[:4]) == [1.0, 2.0, 3.0, 4.0]


def test_parabolic_sar_follows_and_flips_with_the_trend() -> None:
    up = np.linspace(100, 150, 30)
    down = np.linspace(148, 100, 20)
    c = pd.Series(np.concatenate([up, down]))
    sar = compute_parabolic_sar(c * 1.005, c * 0.995, c)
    assert (sar["psar_dir"].iloc[2:30] == 1).all()
    assert (sar["psar"].iloc[2:30] < c.iloc[2:30]).all()
    assert (sar["psar_dir"].iloc[-10:] == -1).all()
    assert (sar["psar"].iloc[-10:] > c.iloc[-10:]).all()


def test_bollinger_squeeze_flags_the_narrowest_bands() -> None:
    bw = pd.Series(np.r_[np.linspace(0.2, 0.1, 130), [0.05]])
    sq = compute_bollinger_squeeze(bw)
    assert sq["bb_bw_rank_126"].iloc[-1] == pytest.approx(1 / 126)
    assert sq["bb_squeeze"].iloc[-1] == 1.0
    assert sq["bb_bw_rank_126"].iloc[:125].isna().all()


def _pattern_frame(last: tuple[float, float, float, float], rising: bool) -> dict[str, pd.Series]:
    base = np.linspace(80, 100, 8) if rising else np.linspace(120, 100, 8)
    o = list(base)
    h = list(base * 1.01)
    lo = list(base * 0.99)
    c = list(base)
    lo_, hi_, op, cl = last
    o.append(op)
    h.append(hi_)
    lo.append(lo_)
    c.append(cl)
    return compute_candlestick_patterns(pd.Series(o), pd.Series(h), pd.Series(lo), pd.Series(c))


def test_hammer_and_hanging_man_need_the_right_prior_trend() -> None:
    shape = (94.0, 101.1, 100.0, 101.0)  # low, high, open, close: long lower shadow
    after_fall = _pattern_frame(shape, rising=False)
    after_rise = _pattern_frame(shape, rising=True)
    assert after_fall["cdl_hammer"].iloc[-1] == 1.0
    assert after_fall["cdl_hanging_man"].iloc[-1] == 0.0
    assert after_rise["cdl_hanging_man"].iloc[-1] == 1.0
    assert after_rise["cdl_shooting_star"].iloc[-1] == 0.0


def test_shooting_star_and_inverted_hammer() -> None:
    shape = (99.0, 106.0, 99.1, 100.0)  # long upper shadow
    assert _pattern_frame(shape, rising=True)["cdl_shooting_star"].iloc[-1] == 1.0
    assert _pattern_frame(shape, rising=False)["cdl_inverted_hammer"].iloc[-1] == 1.0


def test_bollinger_w_bottom_fires_on_the_breakout() -> None:
    rng = np.random.default_rng(3)
    flat = 100 + rng.normal(0, 0.6, 50)
    first_low = [97.0, 94.0, 90.0, 93.0]  # touches the lower band
    rally = [96.0, 98.5, 100.5, 99.0, 97.0]  # back to the middle band
    second_low = [95.0, 93.5, 94.5, 96.5, 98.0, 99.5, 100.0]  # holds inside the band
    breakout = [101.5, 102.0]
    c = pd.Series(np.concatenate([flat, first_low, rally, second_low, breakout]))
    low = c * 0.995
    bands = compute_bollinger_bands(c)
    w = compute_bollinger_w_bottom(low, c, bands["bb_lower"], bands["bb_middle"])
    hits = np.flatnonzero(w.fillna(0).to_numpy() == 1.0)
    assert list(hits) == [len(c) - 2]


def test_rsi_head_and_shoulders_top_and_inverse() -> None:
    top = [50, 52, 55, 62, 55, 52, 50, 56, 70, 58, 51, 50, 54, 61, 55, 52, 51, 47]
    pre = [50.0] * 30
    rsi = pd.Series(pre + [float(v) for v in top])
    hs = compute_rsi_head_shoulders(rsi)
    assert hs.iloc[-1] == -1.0
    assert (hs.iloc[:-1].fillna(0) == 0).all()
    inverse = compute_rsi_head_shoulders(100.0 - rsi)
    assert inverse.iloc[-1] == 1.0


def test_dashboard_signal_summary_reads_the_latest_session() -> None:
    from psx_predictor.dashboard.data import chart_indicators, signal_summary

    ind = chart_indicators(_random_bars(300))
    assert len(ind) == 300
    rows = signal_summary(ind)
    names = [r["Indicator"] for r in rows]
    assert names[:4] == [
        "Heikin-Ashi trend",
        "Parabolic SAR",
        "Awesome Oscillator",
        "Bollinger squeeze",
    ]
    assert "RSI head-and-shoulders" in names
    assert all(r["Reading"] and r["Detail"] for r in rows)
    assert signal_summary(chart_indicators(pd.DataFrame())) == []
