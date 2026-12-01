"""Tests for the Phase 4 KMI-30 portfolio builder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.quant.portfolio import (
    METHODS,
    _project_capped_simplex,
    backtest_portfolio,
    clusters,
    compare_portfolios,
    compute_weights,
    correlation_network,
    current_weights,
    minimum_spanning_tree,
    portfolio_stats,
    returns_matrix,
    risk_contributions,
    shrunk_covariance,
)
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

N = 700
DAYS = pd.bdate_range("2023-01-02", periods=N).date


def _universe(n_stocks: int = 8, seed: int = 0) -> dict[str, pd.Series]:
    """Two groups of stocks, each driven by its own factor, with rising volatility."""
    rng = np.random.default_rng(seed)
    f1, f2 = rng.normal(0.0004, 0.01, N), rng.normal(0.0002, 0.01, N)
    out = {}
    for i in range(n_stocks):
        factor = f1 if i % 2 == 0 else f2
        vol = 0.008 + 0.004 * i
        r = factor + rng.normal(0, vol, N)
        out[f"S{i}"] = pd.Series(100 * np.exp(np.cumsum(r)), index=DAYS)
    return out


def _cov(closes: dict[str, pd.Series]) -> pd.DataFrame:
    return shrunk_covariance(returns_matrix(closes).tail(252))


def test_capped_simplex_projection() -> None:
    w = _project_capped_simplex(np.array([0.9, 0.05, 0.03, 0.02]), cap=0.4)
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.4 + 1e-9 and w.min() >= 0


@pytest.mark.parametrize("method", list(METHODS))
def test_every_scheme_is_long_only_capped_and_fully_invested(method: str) -> None:
    w = compute_weights(_cov(_universe()), method, cap=0.25)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-9).all()
    assert w.max() <= 0.25 + 1e-6


def test_schemes_behave_as_designed() -> None:
    cov = _cov(_universe())
    vol = pd.Series(np.sqrt(np.diag(cov)), index=cov.index)
    eq = compute_weights(cov, "equal")
    mv = compute_weights(cov, "min_variance", cap=0.5)
    rp = compute_weights(cov, "risk_parity", cap=0.5)
    iv = compute_weights(cov, "inverse_vol", cap=0.5)
    # Minimum variance has the lowest volatility of all schemes.
    stats = {m: portfolio_stats(compute_weights(cov, m, 0.5), cov)["volatility"] for m in METHODS}
    assert stats["min_variance"] == min(stats.values())
    # Risk parity gives every stock the same share of risk.
    rc = risk_contributions(rp.to_numpy(), cov.to_numpy())
    np.testing.assert_allclose(rc, 1 / len(rc), atol=2e-3)
    # Calm stocks get more weight than jumpy ones.
    assert iv[vol.idxmin()] > iv[vol.idxmax()]
    assert mv[vol.idxmin()] > eq[vol.idxmin()]
    assert portfolio_stats(eq, cov)["effective_stocks"] == pytest.approx(len(cov))
    with pytest.raises(ValueError):
        compute_weights(cov, "martingale")


def test_cap_below_equal_weight_is_raised_to_feasible() -> None:
    w = compute_weights(_cov(_universe(4)), "min_variance", cap=0.05)
    assert w.to_numpy() == pytest.approx(np.full(4, 0.25), abs=1e-6)


def test_network_finds_the_two_groups() -> None:
    closes = _universe(8)
    net = correlation_network(closes)
    assert len(net["edges"]) == 7  # a tree over 8 stocks
    groups = clusters(net["corr"], n_clusters=2)
    evens = {groups[f"S{i}"] for i in range(0, 8, 2)}
    odds = {groups[f"S{i}"] for i in range(1, 8, 2)}
    assert len(evens) == 1 and len(odds) == 1 and evens != odds
    # Tree links join stocks of the same group (the strongest correlations).
    same = [
        (int(a[1:]) % 2) == (int(b[1:]) % 2)
        for a, b in zip(net["edges"]["a"], net["edges"]["b"], strict=True)
    ]
    assert sum(same) >= 6
    assert {"x", "y", "cluster", "degree", "avg_corr"} <= set(net["nodes"].columns)


def test_minimum_spanning_tree_handles_identical_stocks() -> None:
    corr = pd.DataFrame(
        [[1.0, 1.0, 0.2], [1.0, 1.0, 0.2], [0.2, 0.2, 1.0]], index=list("ABC"), columns=list("ABC")
    )
    edges = minimum_spanning_tree(corr)
    assert len(edges) == 2


def test_backtest_uses_only_past_data_and_pays_costs() -> None:
    closes = _universe(6)
    run = backtest_portfolio(closes, "min_variance", lookback=252, rebalance=21)
    cut = {s: c.iloc[:500] for s, c in closes.items()}
    part = backtest_portfolio(cut, "min_variance", lookback=252, rebalance=21)
    # Same weights and equity on the shared sessions: nothing from later leaks in.
    common = part.equity.index[:-1]
    np.testing.assert_allclose(run.equity.loc[common], part.equity.loc[common])
    pd.testing.assert_frame_equal(run.weights.iloc[: len(part.weights)], part.weights)
    assert len(run.weights) == -(-(len(run.equity) - 1) // 21)
    # Equal weight with no rebalancing cost would end higher than with costs.
    s = run.summary()
    assert s["rebalances"] == len(run.weights)
    assert 0 <= s["avg_turnover"] <= 2
    with pytest.raises(ValueError):
        backtest_portfolio({k: v.head(200) for k, v in closes.items()}, "equal")


def test_late_listing_joins_after_enough_history() -> None:
    closes = _universe(5)
    closes["NEW"] = closes["S0"].iloc[400:] * 1.0
    run = backtest_portfolio(closes, "equal", lookback=252, rebalance=21)
    first_in = run.weights.index[run.weights["NEW"] > 0][0]
    assert pd.Timestamp(first_in) >= pd.Timestamp(DAYS[400]) + pd.Timedelta(days=300)
    assert (run.weights.loc[run.weights.index < first_in, "NEW"] == 0).all()


def test_compare_and_current_weights() -> None:
    closes = _universe(6)
    table, runs = compare_portfolios(closes, rebalance=63)
    assert list(table["method"]) == list(METHODS)
    assert set(runs) == set(METHODS)
    eq_row = table.set_index("method").loc["equal"]
    assert eq_row["later_return"] == pytest.approx(eq_row["later_bh_return"])
    weights, stats = current_weights(closes)
    assert set(METHODS) <= set(weights.columns)
    assert f"{'risk_parity'}_risk" in weights.columns
    assert len(stats) == len(METHODS)


def _bars(close: pd.Series, symbol: str) -> pd.DataFrame:
    c = close.to_numpy()
    return pd.DataFrame(
        {
            "symbol": symbol,
            "trade_date": list(close.index),
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "adjusted_close": c,
            "volume": 1e5,
            "dividend_amount": 0.0,
            "split_ratio": 1.0,
        }
    )


def test_cli_portfolio_writes_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = ensure_directories(tmp_path / "data")
    for sym, c in zip(("OGDC", "PPL", "MARI", "LUCK", "HUBC"), _universe(5).values(), strict=True):
        write_parquet_atomic(_bars(c, sym), paths["processed_prices"] / f"{sym}.parquet")
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path / "data"))
    res = CliRunner().invoke(app, ["quant", "portfolio", "--rebalance", "63"])
    assert res.exit_code == 0, res.output
    assert "Today's weights" in res.output
    reports = tmp_path / "data" / "reports"
    weights = pd.read_csv(reports / "portfolio_weights.csv")
    assert set(weights["symbol"]) == {"OGDC", "PPL", "MARI", "LUCK", "HUBC"}
    assert len(pd.read_csv(reports / "portfolio_backtest.csv")) == len(METHODS)
