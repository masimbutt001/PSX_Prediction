"""Smart money score: footprints, reasons, scan, backtest and CLI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.quant import smart_money as sm


@pytest.fixture(autouse=True)
def _no_recorded_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PSX_KNOWN_ACTIONS", "0")


def _bars(n: int = 200, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))
    return pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2024-01-01", periods=n),
            "symbol": "TEST",
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(100_000, 200_000, n).astype(float),
        }
    )


def test_too_short_history_gives_empty_frame() -> None:
    assert sm.smart_money_frame(_bars(30)).empty
    assert sm.latest_reading("X", sm.smart_money_frame(_bars(30))) is None


def test_accumulation_pattern_scores_high() -> None:
    df = _bars()
    # Last 15 sessions: heavy volume, closes pinned to the high, gently rising.
    for i in range(len(df) - 15, len(df)):
        df.loc[i, "close"] = df.loc[i - 1, "close"] * 1.012
        df.loc[i, "high"] = df.loc[i, "close"]
        df.loc[i, "low"] = df.loc[i, "close"] * 0.98
        df.loc[i, "volume"] = 450_000.0 if i % 3 == 0 else 200_000.0
    frame = sm.smart_money_frame(df)
    last = frame.iloc[-1]
    assert last["score"] >= 40
    assert last["label"] == "Strong accumulation"
    assert last["cmf"] > 0.3
    assert frame["spike_up"].tail(15).sum() >= 3
    r = sm.latest_reading("TEST", frame)
    assert r is not None and r.spikes_up >= 2
    assert any("near the high" in t for t in r.reasons)


def test_distribution_pattern_scores_low() -> None:
    df = _bars(seed=3)
    for i in range(len(df) - 15, len(df)):
        df.loc[i, "close"] = df.loc[i - 1, "close"] * 0.988
        df.loc[i, "low"] = df.loc[i, "close"]
        df.loc[i, "high"] = df.loc[i, "close"] * 1.02
        df.loc[i, "volume"] = 450_000.0 if i % 3 == 0 else 200_000.0
    last = sm.smart_money_frame(df).iloc[-1]
    assert last["score"] <= -40
    assert last["label"] == "Strong distribution"


def test_absorption_and_spike_flags() -> None:
    df = _bars()
    i = len(df) - 1
    df.loc[i, "close"] = df.loc[i - 1, "close"] * 1.002  # barely moved
    df.loc[i, "high"] = df.loc[i, "close"] * 1.001
    df.loc[i, "low"] = df.loc[i, "close"] * 0.97
    df.loc[i, "volume"] = 1_500_000.0
    last = sm.smart_money_frame(df).iloc[-1]
    assert last["rel_volume"] > 5
    assert bool(last["absorption"]) and last["absorption_side"] == 1.0


def test_bullish_divergence_when_price_falls_but_volume_flows_in() -> None:
    df = _bars(seed=5)
    n = len(df)
    # Big volume on small up days, tiny volume on bigger down days: price falls, OBV rises.
    for k, i in enumerate(range(n - 20, n)):
        up = k % 2 == 0
        df.loc[i, "close"] = df.loc[i - 1, "close"] * (1.003 if up else 0.99)
        df.loc[i, "high"] = df.loc[i, "close"] * 1.005
        df.loc[i, "low"] = df.loc[i, "close"] * 0.995
        df.loc[i, "volume"] = 300_000.0 if up else 50_000.0
    last = sm.smart_money_frame(df).iloc[-1]
    assert last["volume_flow"] > 0.1
    assert bool(last["bull_divergence"])
    assert last["c_divergence"] == 1.0


def test_split_is_not_read_as_a_volume_spike() -> None:
    df = _bars()
    i = 150
    df.loc[i:, ["open", "high", "low", "close"]] /= 5.0
    df.loc[i:, "volume"] *= 5.0
    frame = sm.smart_money_frame(df)
    day = frame.index[i]
    assert frame.loc[day, "rel_volume"] < sm.SPIKE_RATIO
    assert not bool(frame.loc[day, "spike_down"])


def test_label_buckets() -> None:
    assert sm.label_for(55) == "Strong accumulation"
    assert sm.label_for(20) == "Accumulation"
    assert sm.label_for(0) == "Neutral"
    assert sm.label_for(-20) == "Distribution"
    assert sm.label_for(-60) == "Strong distribution"
    assert sm.label_for(float("nan")) == "Not enough data"


def test_scan_sorts_by_score() -> None:
    board = sm.scan({"A": _bars(seed=1), "B": _bars(seed=2), "SHORT": _bars(20)})
    assert set(board["symbol"]) == {"A", "B"}
    assert board["score"].is_monotonic_decreasing
    assert {"label", "top_reason", "cmf_20", "spikes_up_10d"} <= set(board.columns)


def test_backtest_buckets_and_auc() -> None:
    frames = {f"S{i}": sm.smart_money_frame(_bars(300, seed=i)) for i in range(3)}
    res = sm.score_backtest(frames)
    b, auc = res["buckets"], res["auc"]
    assert set(b["period"]) == {"Early", "Later", "All"}
    assert set(b["horizon"]) == {5, 10, 20}
    assert b["label"].isin(sm.LABEL_ORDER).all()
    # Buckets of the same period and horizon cover every scored session.
    all10 = b[(b["period"] == "All") & (b["horizon"] == 10)]
    a10 = auc[(auc["period"] == "All") & (auc["horizon"] == 10)]
    assert all10["sessions"].sum() == int(a10["sessions"].iloc[0])
    assert ((auc["auc"].dropna() >= 0) & (auc["auc"].dropna() <= 1)).all()


def test_auc_matches_definition() -> None:
    score = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    up = score > 5
    assert sm._auc(score, up) == pytest.approx(1.0)
    assert sm._auc(score, ~up) == pytest.approx(0.0)


def test_cli_scan_and_backtest(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from psx_predictor.cli import smart_money as cli
    from psx_predictor.storage.parquet_io import write_parquet_atomic

    paths = {
        "processed_prices": tmp_path / "prices",  # type: ignore[operator]
        "processed_index": tmp_path / "index",  # type: ignore[operator]
        "reports": tmp_path / "reports",  # type: ignore[operator]
    }
    paths["processed_prices"].mkdir()
    for i, sym in enumerate(("AAA", "BBB")):
        df = _bars(300, seed=i)
        df["symbol"] = sym
        write_parquet_atomic(df, paths["processed_prices"] / f"{sym}.parquet")
    monkeypatch.setattr(cli, "_setup", lambda s, a: (None, paths, ["AAA", "BBB"]))
    runner = CliRunner()
    res = runner.invoke(cli.smart_money_app, ["scan", "--all", "--reasons"])
    assert res.exit_code == 0, res.output
    assert (paths["reports"] / "smart_money_scan.csv").exists()
    res = runner.invoke(cli.smart_money_app, ["backtest", "--all"])
    assert res.exit_code == 0, res.output
    assert (paths["reports"] / "smart_money_backtest.csv").exists()
    assert (paths["reports"] / "smart_money_auc.csv").exists()
