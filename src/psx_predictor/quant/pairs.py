"""Pairs scanner for the KMI-30 and a long-only pair rule.

Two stocks are a candidate pair when the gap between their log prices (after a hedge
ratio) keeps returning to its average: the Engle-Granger test. With 30 stocks there are
435 pairs, so about 22 pass a 5% test by luck alone; a pair is only called stable when
it also passed on the window before.

Shorting is not practical on PSX (and not Shariah-compliant), so the pair rule only
ever holds the leg that has fallen behind, never shorts the leg that ran ahead.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from psx_predictor.backtesting.periods import split_summary
from psx_predictor.backtesting.simulator import TransactionCostModel

# MacKinnon (2010) critical values for the Engle-Granger test, two variables, constant.
EG_CRITICAL = {0.01: -3.90, 0.05: -3.34, 0.10: -3.04}
# Dickey-Fuller 5% critical value (constant): a leg below this is already mean-reverting
# on its own, and any partner would look "cointegrated" with it, so the pair is skipped.
ADF_UNIT_ROOT_5PCT = -2.86


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    """y = alpha + beta * x + e. Returns (alpha, beta, residuals)."""
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[0]), float(coef[1]), y - X @ coef


def adf_tstat(series: np.ndarray, lags: int = 1) -> float:
    """Augmented Dickey-Fuller t statistic on `series` (constant, `lags` lagged diffs).
    More negative means more mean-reverting."""
    e = np.asarray(series, dtype=float)
    de = np.diff(e)
    n = len(de) - lags
    if n < 20:
        return float("nan")
    cols = [np.ones(n), e[lags:-1]]
    for i in range(1, lags + 1):
        cols.append(de[lags - i : len(de) - i])
    X = np.column_stack(cols)
    y = de[lags:]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = n - X.shape[1]
    if dof <= 0:
        return float("nan")
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return float("nan")
    se = float(np.sqrt(cov[1, 1]))
    return float(coef[1] / se) if se > 0 else float("nan")


def half_life(spread: np.ndarray) -> float:
    """Sessions for a gap to halve, from Δe = a + g·e(t-1); inf when it does not revert."""
    e = np.asarray(spread, dtype=float)
    _, g, _ = ols(np.diff(e), e[:-1])
    if g >= 0 or g <= -1:
        return float("inf") if g >= 0 else 1.0
    return float(-np.log(2) / np.log(1 + g))


def engle_granger(y: pd.Series, x: pd.Series) -> dict[str, Any]:
    """Engle-Granger test on two log-price series on the same dates."""
    ly, lx = np.log(y.to_numpy(dtype=float)), np.log(x.to_numpy(dtype=float))
    alpha, beta, resid = ols(ly, lx)
    t = adf_tstat(resid)
    return {
        "alpha": alpha,
        "beta": beta,
        "adf_t": t,
        "cointegrated": bool(np.isfinite(t) and t < EG_CRITICAL[0.05]),
        "half_life": half_life(resid),
        "corr": float(np.corrcoef(np.diff(ly), np.diff(lx))[0, 1]),
        "spread_sd": float(resid.std(ddof=1)),
    }


def align_closes(closes: dict[str, pd.Series]) -> pd.DataFrame:
    """One column per stock on the sessions where every stock traded."""
    frame = pd.DataFrame({s: c for s, c in closes.items() if c is not None and len(c)})
    return frame.sort_index().dropna()


def scan_pairs(
    closes: dict[str, pd.Series],
    lookback: int = 504,
    sectors: Optional[dict[str, str]] = None,
    min_corr: float = 0.0,
) -> pd.DataFrame:
    """Every pair tested on its last `lookback` common sessions and on the window before.

    Columns: a, b, sector_a, sector_b, same_sector, beta, adf_t, cointegrated,
    legs_wander (neither stock mean-reverts on its own, which the test assumes),
    prior_adf_t, stable, half_life, corr, z_now, sessions. Stable pairs first, then
    other passing pairs, then the rest, each strongest (most negative adf_t) first.
    The leg named `a` is the one regressed on `b`.
    """
    rows: list[dict[str, Any]] = []
    sectors = sectors or {}
    syms = sorted(s for s, c in closes.items() if c is not None and len(c) > 60)
    for a, b in itertools.combinations(syms, 2):
        both = pd.concat([closes[a], closes[b]], axis=1, keys=[a, b]).dropna()
        if len(both) < 120:
            continue
        recent = both.tail(lookback)
        prior = both.iloc[: max(len(both) - lookback, 0)].tail(lookback)
        # Test both ways round and keep the stronger one, so symbol order does not matter.
        best = None
        for y, x in ((a, b), (b, a)):
            res = engle_granger(recent[y], recent[x])
            if best is None or (
                np.nan_to_num(res["adf_t"], nan=0) < np.nan_to_num(best[2]["adf_t"], nan=0)
            ):
                best = (y, x, res)
        assert best is not None
        y, x, res = best
        if abs(res["corr"]) < min_corr:
            continue
        legs_wander = all(
            adf_tstat(np.log(recent[s].to_numpy(dtype=float))) > ADF_UNIT_ROOT_5PCT for s in (a, b)
        )
        res["cointegrated"] = bool(res["cointegrated"] and legs_wander)
        prior_t = float("nan")
        if len(prior) >= 120:
            prior_t = engle_granger(prior[y], prior[x])["adf_t"]
        spread = np.log(recent[y]) - (res["alpha"] + res["beta"] * np.log(recent[x]))
        z_now = float(spread.iloc[-1] / res["spread_sd"]) if res["spread_sd"] > 0 else 0.0
        rows.append(
            {
                "a": y,
                "b": x,
                "sector_a": sectors.get(y, ""),
                "sector_b": sectors.get(x, ""),
                "same_sector": bool(sectors.get(y) and sectors.get(y) == sectors.get(x)),
                "beta": res["beta"],
                "adf_t": res["adf_t"],
                "cointegrated": res["cointegrated"],
                "legs_wander": legs_wander,
                "prior_adf_t": prior_t,
                "stable": bool(
                    res["cointegrated"] and np.isfinite(prior_t) and prior_t < EG_CRITICAL[0.05]
                ),
                "half_life": res["half_life"],
                "corr": res["corr"],
                "z_now": z_now,
                "sessions": len(recent),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Pairs that pass come first (stable ones on top), then the rest, strongest first.
    return out.sort_values(
        ["stable", "cointegrated", "adf_t"], ascending=[False, False, True]
    ).reset_index(drop=True)


def rolling_spread(
    a: pd.Series, b: pd.Series, formation: int = 252, z_window: int = 60
) -> pd.DataFrame:
    """Spread log(a) - beta·log(b) with beta from the trailing `formation` sessions, and
    its z-score against the trailing `z_window` sessions. Only past data feeds each day."""
    both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    la, lb = np.log(both["a"]), np.log(both["b"])
    cov = la.rolling(formation).cov(lb)
    var = lb.rolling(formation).var()
    beta = cov / var
    alpha = la.rolling(formation).mean() - beta * lb.rolling(formation).mean()
    spread = la - (alpha + beta * lb)
    mean = spread.rolling(z_window).mean()
    sd = spread.rolling(z_window).std()
    z = (spread - mean) / sd
    return pd.DataFrame(
        {"a": both["a"], "b": both["b"], "beta": beta, "spread": spread, "z": z},
        index=both.index,
    )


@dataclass
class PairRun:
    """Result of the long-only pair rule on one pair."""

    a: str
    b: str
    frame: pd.DataFrame  # spread, z, pos_a, pos_b, strategy and benchmark equity
    trades: int
    summary_periods: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        eq = self.frame["equity"]
        bench = self.frame["bench_equity"]
        held = ((self.frame["pos_a"] + self.frame["pos_b"]) > 0).mean()
        peak = eq.cummax()
        return {
            "a": self.a,
            "b": self.b,
            "sessions": len(self.frame),
            "trades": self.trades,
            "exposure": float(held),
            "total_return": float(eq.iloc[-1] - 1.0),
            "bh_return": float(bench.iloc[-1] - 1.0),
            "excess": float(eq.iloc[-1] - bench.iloc[-1]),
            "max_drawdown": float((eq / peak - 1).min()),
            **self.summary_periods,
        }


def pair_backtest(
    a: pd.Series,
    b: pd.Series,
    names: tuple[str, str] = ("A", "B"),
    formation: int = 252,
    z_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    max_hold: int = 40,
    split_date: Optional[dt.date] = None,
    long_legs: tuple[str, ...] = ("a", "b"),
    benchmark: str = "both",
) -> PairRun:
    """Long-only pair rule: when the spread is `entry_z` below normal, a is cheap, so
    hold a; when it is `entry_z` above, hold b. Exit when |z| falls to `exit_z`, or after
    `max_hold` sessions. Decided at a session's close, so each day earns the next day's
    return; costs are PSX's one-way friction on every switch.

    Benchmark: half in each stock, bought on the first session and held
    (``benchmark="a"``: all in a). ``long_legs=("a",)`` only ever buys a.
    """
    sp = rolling_spread(a, b, formation, z_window).dropna()
    if len(sp) < 60:
        raise ValueError("Not enough common history for the pair rule.")
    z = sp["z"].to_numpy()
    n = len(z)
    pos_a = np.zeros(n)
    pos_b = np.zeros(n)
    held = 0  # 0 flat, 1 holding a, 2 holding b
    age = 0
    trades = 0
    for i in range(n):
        if held:
            age += 1
            if (
                abs(z[i]) <= exit_z
                or age >= max_hold
                or (held == 1 and z[i] > entry_z)
                or (held == 2 and z[i] < -entry_z)
            ):
                held = 0
        if not held:
            if z[i] <= -entry_z and "a" in long_legs:
                held, age, trades = 1, 0, trades + 1
            elif z[i] >= entry_z and "b" in long_legs:
                held, age, trades = 2, 0, trades + 1
        pos_a[i] = 1.0 if held == 1 else 0.0
        pos_b[i] = 1.0 if held == 2 else 0.0
    ra = sp["a"].pct_change().fillna(0.0).to_numpy()
    rb = sp["b"].pct_change().fillna(0.0).to_numpy()
    prev_a = np.r_[0.0, pos_a[:-1]]
    prev_b = np.r_[0.0, pos_b[:-1]]
    cost = TransactionCostModel().total_one_way_pct
    turnover = np.abs(np.diff(np.r_[0.0, pos_a])) + np.abs(np.diff(np.r_[0.0, pos_b]))
    daily = prev_a * ra + prev_b * rb - cost * turnover
    equity = np.cumprod(1.0 + daily)
    growth_a = sp["a"] / sp["a"].iloc[0]
    bench = growth_a if benchmark == "a" else 0.5 * growth_a + 0.5 * (sp["b"] / sp["b"].iloc[0])
    frame = sp.assign(pos_a=pos_a, pos_b=pos_b, equity=equity, bench_equity=bench.to_numpy())
    dates = [pd.Timestamp(d).date() for d in frame.index]
    entries = [
        dates[i] for i in range(n) if (pos_a[i] + pos_b[i]) > 0 and (prev_a[i] + prev_b[i]) == 0
    ]
    periods = split_summary(
        pd.DataFrame({"trade_date": dates, "total_equity": equity}),
        pd.DataFrame({"trade_date": dates, "total_equity": bench.to_numpy()}),
        1.0,
        split_date=split_date,
        trade_entry_dates=entries,
    )
    return PairRun(names[0], names[1], frame, trades, periods)
