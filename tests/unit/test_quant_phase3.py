"""Tests for Phase 3: Monte Carlo risk, realised volatility, pairs, Oil Money and
expected moves around results."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.quant.events import event_moves, expected_move, results_dates
from psx_predictor.quant.oil_money import (
    macro_drivers,
    oil_money_backtest,
    oil_money_study,
    seeded_indicators,
)
from psx_predictor.quant.pairs import (
    EG_CRITICAL,
    adf_tstat,
    engle_granger,
    half_life,
    pair_backtest,
    rolling_spread,
    scan_pairs,
)
from psx_predictor.quant.risk import (
    DAILY_LIMIT,
    adjusted_closes,
    monte_carlo_cone,
    realised_vol,
    simulate_paths,
    var_backtest,
    var_cvar,
)
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

N = 800
DAYS = pd.bdate_range("2023-01-02", periods=N).date


def _walk(seed: int, drift: float = 0.0003, vol: float = 0.02, start: float = 100.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(start * np.exp(np.cumsum(rng.normal(drift, vol, N))), index=DAYS)


def _pair(seed: int = 6) -> tuple[pd.Series, pd.Series]:
    """b is a random walk; a = b^0.8 times a mean-reverting gap."""
    rng = np.random.default_rng(seed)
    b = _walk(seed + 1)
    gap = np.zeros(N)
    for i in range(1, N):
        gap[i] = 0.85 * gap[i - 1] + rng.normal(0, 0.02)
    a = pd.Series(3.0 * np.exp(0.8 * np.log(b.to_numpy()) + gap), index=DAYS)
    return a, b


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


def _macro(stock: pd.Series, seed: int = 9) -> pd.DataFrame:
    """Brent leads the stock by one session (yesterday's Brent move feeds today)."""
    rng = np.random.default_rng(seed)
    brent_r = rng.normal(0, 0.02, N)
    brent = 80 * np.exp(np.cumsum(brent_r))
    usd = 280 * np.exp(np.cumsum(rng.normal(0, 0.002, N)))
    return pd.DataFrame(
        {
            "session_date": [d.isoformat() for d in DAYS],
            "brent_crude": brent,
            "usd_pkr": usd,
            "kse100_index": 80_000 * np.exp(np.cumsum(rng.normal(0, 0.01, N))),
        }
    )


# --------------------------------------------------------------------------- risk


def test_simulated_paths_respect_the_daily_limit_and_shape() -> None:
    rets = np.r_[np.full(30, 0.3), np.full(30, -0.3)]
    sims = simulate_paths(rets, horizon=21, n_paths=500)
    assert sims.shape == (500, 21)
    assert sims.max() <= np.log(1 + DAILY_LIMIT) + 1e-12
    assert sims.min() >= np.log(1 - DAILY_LIMIT) - 1e-12
    with pytest.raises(ValueError):
        simulate_paths(np.zeros(5), 21, 10)
    with pytest.raises(ValueError):
        simulate_paths(rets, 21, 10, method="garch")


def test_var_and_cvar_on_known_outcomes() -> None:
    end = np.log1p(np.linspace(-0.20, 0.19, 40))  # 40 equally likely outcomes
    v, cv = var_cvar(end, 0.95)
    assert v == pytest.approx(0.19, abs=0.01)
    assert cv >= v
    assert var_cvar(np.log1p(np.full(10, 0.05)), 0.95) == (0.0, 0.0)


def test_monte_carlo_cone_is_ordered_and_reproducible() -> None:
    c = _walk(1)
    cone = monte_carlo_cone(c, horizon=21, n_paths=2000)
    assert len(cone.dates) == 21 and cone.dates[0] > DAYS[-1]
    assert (cone.bands[5] <= cone.bands[50]).all() and (cone.bands[50] <= cone.bands[95]).all()
    s = cone.summary()
    assert s["low_5"] < s["last_price"] < s["high_95"]
    assert 0 < s["var_95"] < s["var_99"] < 1
    assert s["cvar_95"] >= s["var_95"]
    again = monte_carlo_cone(c, horizon=21, n_paths=2000)
    np.testing.assert_allclose(cone.bands[50], again.bands[50])
    # A calmer stock has a narrower cone.
    calm = monte_carlo_cone(_walk(1, vol=0.005), horizon=21, n_paths=2000)
    assert calm.var[0.95] < cone.var[0.95]
    with pytest.raises(ValueError):
        monte_carlo_cone(c.head(30))


def test_var_backtest_breach_rate_is_reasonable_on_a_random_walk() -> None:
    bt = var_backtest(_walk(2), horizon=10, n_paths=500)
    assert bt["windows"] >= 25
    assert 0.0 <= bt["breach_rate"] <= 0.25


def test_realised_vol_regime_spots_a_stormy_finish() -> None:
    rng = np.random.default_rng(4)
    r = np.r_[rng.normal(0, 0.01, 700), rng.normal(0, 0.04, 30)]
    c = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2022-01-03", periods=730).date)
    vol = realised_vol(c)
    assert vol["regime"] == "Stormy"
    assert vol["percentile"] > 0.9
    assert vol["vol_short"] > vol["vol_1y"]
    quiet = np.r_[rng.normal(0, 0.02, 700), rng.normal(0, 0.004, 30)]
    calm = realised_vol(pd.Series(100 * np.exp(np.cumsum(quiet)), index=c.index))
    assert calm["regime"] == "Calm"
    assert realised_vol(c.head(30)) == {}


def test_adjusted_closes_sorts_and_drops_bad_rows() -> None:
    bars = _bars(_walk(3).head(50), "LUCK").iloc[::-1]
    bars.loc[bars.index[0], "adjusted_close"] = 0.0
    out = adjusted_closes(bars, apply_actions=False)
    assert out.index.is_monotonic_increasing
    assert len(out) == 49
    assert adjusted_closes(pd.DataFrame()).empty


# --------------------------------------------------------------------------- pairs


def test_adf_and_half_life_separate_reverting_from_random_series() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 600)
    ar = np.zeros(600)
    for i in range(1, 600):
        ar[i] = 0.7 * ar[i - 1] + noise[i]
    assert adf_tstat(ar) < EG_CRITICAL[0.01]
    assert adf_tstat(np.cumsum(noise)) > EG_CRITICAL[0.10]
    assert half_life(ar) == pytest.approx(np.log(2) / -np.log(0.7), rel=0.3)
    assert half_life(np.arange(100.0) ** 1.5) == float("inf")


def test_engle_granger_finds_the_planted_pair() -> None:
    a, b = _pair()
    res = engle_granger(a, b)
    assert res["cointegrated"]
    assert res["beta"] == pytest.approx(0.8, abs=0.1)
    # Unrelated random walks pass only now and then (about 5% of the time).
    passes = sum(engle_granger(_walk(100 + i), _walk(200 + i))["cointegrated"] for i in range(20))
    assert passes <= 4


def test_scan_pairs_ranks_the_real_pair_first_and_flags_stability() -> None:
    a, b = _pair()
    closes = {"AAA": a, "BBB": b, "CCC": _walk(21), "DDD": _walk(22)}
    sectors = {"AAA": "Cement", "BBB": "Cement", "CCC": "Banks", "DDD": "Fertilizer"}
    scan = scan_pairs(closes, lookback=400, sectors=sectors)
    assert len(scan) == 6
    top = scan.iloc[0]
    assert {top["a"], top["b"]} == {"AAA", "BBB"}
    assert top["cointegrated"] and top["stable"] and top["same_sector"]
    passing = scan[scan["cointegrated"]]
    assert scan.head(len(passing))["cointegrated"].all()
    assert passing[~passing["stable"]]["adf_t"].is_monotonic_increasing
    # Symbol order does not change the answer.
    swapped = scan_pairs({"BBB": b, "AAA": a}, lookback=400)
    assert swapped.iloc[0]["adf_t"] == pytest.approx(top["adf_t"])


def test_rolling_spread_never_looks_ahead() -> None:
    a, b = _pair()
    full = rolling_spread(a, b, formation=200, z_window=40)
    part = rolling_spread(a.head(500), b.head(500), formation=200, z_window=40)
    np.testing.assert_allclose(full["z"].iloc[:500], part["z"], equal_nan=True)


def test_pair_backtest_is_long_only_and_profits_from_a_reverting_gap() -> None:
    a, b = _pair()
    run = pair_backtest(a, b, ("AAA", "BBB"), formation=200, z_window=40)
    f = run.frame
    assert set(np.unique(f["pos_a"] + f["pos_b"])) <= {0.0, 1.0}  # never both, never short
    assert run.trades > 5
    s = run.summary()
    assert s["excess"] > 0
    assert 0 < s["exposure"] < 1
    assert s["split_date"] is not None
    # Long only one leg: b is never bought.
    one = pair_backtest(a, b, formation=200, z_window=40, long_legs=("a",), benchmark="a")
    assert one.frame["pos_b"].sum() == 0
    np.testing.assert_allclose(one.frame["bench_equity"], one.frame["a"] / one.frame["a"].iloc[0])
    with pytest.raises(ValueError):
        pair_backtest(a.head(100), b.head(100))


# --------------------------------------------------------------------------- oil money


def test_macro_drivers_drop_the_backfilled_start() -> None:
    m = _macro(_walk(1))
    m.loc[:9, "brent_crude"] = float(m.loc[10, "brent_crude"])
    drv = macro_drivers(m)
    assert drv.index[0] == DAYS[10]
    assert drv["brent_pkr"].iloc[0] == pytest.approx(drv["brent"].iloc[0] * drv["usd_pkr"].iloc[0])
    assert macro_drivers(pd.DataFrame()).empty


def test_oil_study_spots_brent_leading_the_stock() -> None:
    m = _macro(_walk(1))
    brent_r = np.log(m["brent_crude"]).diff().fillna(0).to_numpy()
    rng = np.random.default_rng(1)
    stock_r = 0.6 * np.r_[0.0, brent_r[:-1]] + rng.normal(0, 0.01, N)
    stock = pd.Series(100 * np.exp(np.cumsum(stock_r)), index=DAYS)
    study = oil_money_study({"OGDC": stock, "NOISE": _walk(30)}, m, max_lag=3)
    s = study["summary"].set_index("symbol")
    assert s.loc["OGDC", "corr_brent_lag1"] > 0.5
    assert abs(s.loc["OGDC", "corr_brent"]) < 0.2
    assert s.loc["OGDC", "granger_brent_to_stock_p"] < 0.01
    assert s.loc["OGDC", "t_brent_lag1"] > 10
    assert s.loc["NOISE", "granger_brent_to_stock_p"] > 0.01
    ll = study["lead_lag"]
    best = ll[ll["symbol"] == "OGDC"].sort_values("corr").iloc[-1]
    assert best["lag"] == 1
    assert set(study["rolling"].columns) == {"OGDC", "NOISE"}


def test_oil_money_backtest_only_holds_the_stock() -> None:
    stock = _walk(1)
    run = oil_money_backtest(stock, _macro(stock), "OGDC")
    assert run.frame["pos_b"].sum() == 0
    assert run.summary()["a"] == "OGDC"
    with pytest.raises(ValueError):
        oil_money_backtest(stock, pd.DataFrame())


def test_seeded_macro_is_detected(tmp_path: Path) -> None:
    f = tmp_path / "macro_raw.parquet"
    pd.DataFrame(
        {"indicator": ["BRENT_CRUDE", "USD_PKR"], "source": ["ICE Seed", "Yahoo Finance"]}
    ).to_parquet(f)
    assert seeded_indicators(f) == ["BRENT_CRUDE"]
    assert seeded_indicators(tmp_path / "missing.parquet") == []


# --------------------------------------------------------------------------- results


def _news() -> pd.DataFrame:
    rows = [
        ("2024-02-20T06:00:00Z", "OGDC", "Financial results for the half year", ""),
        ("2024-02-21T06:00:00Z", "OGDC", "Profit after tax rises", ""),  # same event
        # The report itself is sent out weeks after the results, so it is not a new event.
        ("2024-03-20T06:00:00Z", "OGDC", "Transmission of quarterly report", "REPORT_FILED"),
        ("2024-04-18T06:00:00Z", "OGDC", "Board meeting, financial results", "BOARD_MEETING"),
        ("2024-04-25T06:00:00Z", "OGDC", "Financial results for the quarter", "EARNINGS"),
        ("2024-08-20T06:00:00Z", "OGDC", "Company update", "EARNINGS"),
        ("2024-05-01T06:00:00Z", "PPL", "Financial results", ""),
        ("2024-06-01T06:00:00Z", "OGDC", "New well spudded", ""),
    ]
    return pd.DataFrame(
        rows, columns=["published_at", "primary_symbol", "headline", "event_category"]
    ).assign(matched_symbols=[[] for _ in rows])


def test_results_dates_filters_by_stock_and_merges_nearby_notices() -> None:
    days = results_dates(_news(), "OGDC")
    assert days == [dt.date(2024, 2, 20), dt.date(2024, 4, 25), dt.date(2024, 8, 20)]
    assert results_dates(_news(), "PPL") == [dt.date(2024, 5, 1)]
    assert results_dates(pd.DataFrame(), "OGDC") == []


def test_event_moves_and_expected_move() -> None:
    c = pd.Series(100.0, index=DAYS)
    jumps = [DAYS[100], DAYS[300], DAYS[500]]
    for d in jumps:
        c[c.index >= d] *= 1.08
    moves = event_moves(c, jumps, window=3)
    assert list(moves["move"]) == pytest.approx([0.08] * 3)
    # A notice on a holiday maps to the next session.
    sat = DAYS[100] - dt.timedelta(days=DAYS[100].weekday() + 2)
    next_session = next(d for d in DAYS if d >= sat)
    assert sat.weekday() == 5
    assert event_moves(c, [sat], window=3)["session"].iloc[0] == next_session
    noisy = c * np.exp(np.random.default_rng(0).normal(0, 0.001, N))
    em = expected_move(noisy, jumps, window=3)
    assert em["events"] == 3
    assert em["results_move"] == pytest.approx(0.08, abs=0.01)
    assert em["ratio"] > 5
    assert em["up_share"] == 1.0
    assert em["vol_move"] > 0
    assert expected_move(noisy, jumps[:2])["results_move"] is None


# --------------------------------------------------------------------------- CLI


def test_quant_cli_commands_write_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = ensure_directories(tmp_path / "data")
    a, b = _pair()
    series = {"OGDC": a, "PPL": b, "MARI": _walk(40), "LUCK": _walk(41)}
    for sym, c in series.items():
        write_parquet_atomic(_bars(c, sym), paths["processed_prices"] / f"{sym}.parquet")
    write_parquet_atomic(_macro(a), paths["processed_macro"] / "macro_daily.parquet")
    write_parquet_atomic(_news(), paths["processed_news"] / "news_signals.parquet")
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path / "data"))
    run = CliRunner()
    reports = tmp_path / "data" / "reports"

    res = run.invoke(app, ["quant", "risk", "--all", "--paths", "500", "--check"])
    assert res.exit_code == 0, res.output
    assert "VaR 95%" in res.output
    risk = pd.read_csv(reports / "risk_summary.csv")
    assert set(risk["symbol"]) == set(series)

    res = run.invoke(app, ["quant", "pairs", "--backtest", "--lookback", "400"])
    assert res.exit_code == 0, res.output
    scan = pd.read_csv(reports / "pairs_scan.csv")
    assert len(scan) == 6
    assert {scan.iloc[0]["a"], scan.iloc[0]["b"]} == {"OGDC", "PPL"}
    assert (reports / "pairs_backtest.csv").exists()

    res = run.invoke(app, ["quant", "oil", "--symbols", "OGDC,PPL"])
    assert res.exit_code == 0, res.output
    assert "Lead-lag" in res.output
    oil = pd.read_csv(reports / "oil_money.csv")
    assert set(oil["symbol"]) == {"OGDC", "PPL"}

    res = run.invoke(app, ["quant", "results-move", "--symbol", "OGDC,PPL"])
    assert res.exit_code == 0, res.output
    assert (reports / "results_moves.csv").exists()
