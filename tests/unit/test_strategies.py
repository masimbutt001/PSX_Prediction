"""Tests for the Phase 2 strategy library and the all-strategies comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.backtesting.strategies import (
    STRATEGIES,
    WARMUP_SESSIONS,
    compare_strategies,
    dual_thrust,
    get_strategy,
    hold_from_events,
    prepare_frame,
    run_strategy,
    summarize_comparison,
)
from psx_predictor.cli.main import app
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories


def _bars(n: int = 520, seed: int = 11, symbol: str = "LUCK") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.01, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {
            "symbol": symbol,
            "trade_date": pd.bdate_range("2023-01-02", periods=n).date,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "adjusted_close": c,
            "volume": rng.integers(100_000, 1_000_000, n).astype(float),
            "dividend_amount": 0.0,
            "split_ratio": 1.0,
            "is_upper_lock": False,
            "is_lower_lock": False,
        }
    )


def test_hold_from_events_entries_exits_stops_and_time_limit() -> None:
    entries = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    exits = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    pos = hold_from_events(entries, exits)
    assert list(pos) == [0, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    timed = hold_from_events(entries, np.zeros(10, dtype=bool), max_hold=2)
    assert list(timed[:5]) == [0, 1, 1, 0, 0]
    close = np.array([10, 10, 9, 8, 8, 8, 8, 8, 8, 8], dtype=float)
    stops = np.full(10, 9.5)
    stopped = hold_from_events(entries, np.zeros(10, dtype=bool), close=close, stops=stops)
    assert list(stopped[:4]) == [0, 1, 0, 0]


def test_every_strategy_gives_long_flat_signals_without_look_ahead() -> None:
    bars = _bars()
    full = prepare_frame(bars)
    part = prepare_frame(bars.iloc[:400])
    for key, strat in STRATEGIES.items():
        sig_full = np.nan_to_num(strat.signals(full))
        sig_part = np.nan_to_num(strat.signals(part))
        assert set(np.unique(sig_full)) <= {0.0, 1.0}, key
        np.testing.assert_array_equal(sig_full[:400], sig_part, err_msg=key)


def test_dual_thrust_buys_a_breakout_and_sells_a_breakdown() -> None:
    c = np.array([100.0] * 6 + [104.0, 104.0, 95.0, 95.0])
    df = pd.DataFrame({"open": [100.0] * 10, "high": c + 1, "low": c - 1, "close": c})
    pos = dual_thrust(df, lookback=4)
    assert pos[6] == 1.0  # 104 > 100 + 0.5 * 2
    assert pos[8] == 0.0  # 95 < 100 - 0.5 * range


def test_run_strategy_compares_with_buy_and_hold_on_the_same_sessions() -> None:
    run = run_strategy(_bars(), "psar", "LUCK")
    sim, bench = run.simulation.equity_curve, run.benchmark.equity_curve
    assert len(sim) == len(bench) == 520 - WARMUP_SESSIONS
    assert list(sim["trade_date"]) == list(bench["trade_date"])
    s = run.summary()
    assert s["strategy"] == "Parabolic SAR"
    assert 0.0 <= s["exposure"] <= 1.0
    assert s["split_date"] is not None
    with pytest.raises(ValueError):
        run_strategy(_bars(150), "psar")


def test_get_strategy_by_key_or_name() -> None:
    assert get_strategy("Heikin-Ashi trend").key == "heikin_ashi"
    assert get_strategy("AO_SAUCER").name == "Awesome Oscillator saucer"
    with pytest.raises(KeyError):
        get_strategy("martingale")


def test_compare_and_summarize() -> None:
    rows = compare_strategies(
        {"AAA": _bars(seed=1, symbol="AAA"), "BBB": _bars(seed=2, symbol="BBB"), "CCC": _bars(150)},
        strategies=["psar", "ma_crossover"],
    )
    assert set(rows["symbol"]) == {"AAA", "BBB"}
    assert set(rows["key"]) == {"psar", "ma_crossover", "swing"}
    summary = summarize_comparison(rows)
    assert len(summary) == 3
    assert (summary["stocks"] == 2).all()
    assert summary["later_excess"].is_monotonic_decreasing
    assert summarize_comparison(pd.DataFrame()).empty


def test_cli_compare_writes_a_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = ensure_directories(tmp_path / "data")
    for i, sym in enumerate(("OGDC", "PPL")):
        write_parquet_atomic(
            _bars(seed=i, symbol=sym), paths["processed_prices"] / f"{sym}.parquet"
        )
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path / "data"))
    res = CliRunner().invoke(app, ["backtest", "--strategy", "compare", "--all"])
    assert res.exit_code == 0, res.output
    assert "All strategies vs buy and hold" in res.output
    report = pd.read_csv(tmp_path / "data" / "reports" / "strategy_comparison.csv")
    assert set(report["symbol"]) == {"OGDC", "PPL"}
    assert report["key"].nunique() == len(STRATEGIES) + 1
    one = CliRunner().invoke(app, ["backtest", "--strategy", "psar", "--symbol", "OGDC"])
    assert one.exit_code == 0, one.output
    assert "Parabolic SAR vs buy and hold" in one.output
