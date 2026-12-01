"""Oil Money study: do Brent crude and the rupee move Pakistan's oil and gas explorers?

OGDC, PPL and MARI sell oil and gas at prices linked to international benchmarks in
US dollars, so their earnings in rupees should follow Brent times USD/PKR. This module
measures how closely their daily prices actually track those drivers, whether Brent
moves first (lead-lag and Granger tests), and runs a long-only rule that buys a stock
when it has fallen well below the level Brent in rupees implies.

Timing: Brent's settlement for a date comes after the PSX close on that date (PSX shuts
at 15:30 Karachi time, about 10:30 in London). So Brent on the same date is not yet
known at the PSX close; only Brent from the day before can be traded on.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from psx_predictor.quant.pairs import PairRun, pair_backtest

DRIVERS = ("brent", "usd_pkr", "brent_pkr", "kse100")


def macro_drivers(macro: pd.DataFrame) -> pd.DataFrame:
    """Brent (USD), USD/PKR, Brent in rupees and KSE-100, indexed by session date.

    Sessions where Brent did not change (holidays carried forward) are kept but their
    return is zero; leading sessions filled backwards before the first real value are
    dropped.
    """
    if macro is None or macro.empty or "session_date" not in macro.columns:
        return pd.DataFrame(columns=list(DRIVERS))
    m = macro.copy()
    m["session_date"] = pd.to_datetime(m["session_date"]).dt.date
    m = m.drop_duplicates("session_date", keep="last").set_index("session_date").sort_index()
    out = pd.DataFrame(index=m.index)
    out["brent"] = m.get("brent_crude")
    out["usd_pkr"] = m.get("usd_pkr")
    out["kse100"] = m.get("kse100_index")
    out = out.astype(float)
    out["brent_pkr"] = out["brent"] * out["usd_pkr"]
    # The daily table back-fills before the first observation: drop that flat start.
    first_move = out["brent"].diff().fillna(0).ne(0).to_numpy().argmax()
    if first_move > 1:
        out = out.iloc[first_move - 1 :]
    return out[list(DRIVERS)].where(lambda f: f > 0)


def seeded_indicators(raw_macro_file: Path) -> list[str]:
    """Indicators whose stored history includes generated placeholder values (sources
    ending in "Seed"), which would make any study on them meaningless."""
    if not raw_macro_file.exists():
        return []
    try:
        raw = pd.read_parquet(raw_macro_file, columns=["indicator", "source"])
    except Exception:
        return []
    seeded = raw[raw["source"].astype(str).str.contains("seed", case=False)]
    return sorted(seeded["indicator"].astype(str).unique())


def _returns(frame: pd.DataFrame) -> pd.DataFrame:
    return np.log(frame).diff()


def _granger_p(y: np.ndarray, x: np.ndarray, lags: int) -> float:
    """p-value that lags of x add nothing to lags of y in predicting y (F test)."""
    from scipy import stats

    n = len(y)
    rows = n - lags
    if rows < 3 * lags + 20:
        return float("nan")
    Y = y[lags:]
    own = [y[lags - i : n - i] for i in range(1, lags + 1)]
    other = [x[lags - i : n - i] for i in range(1, lags + 1)]
    Xr = np.column_stack([np.ones(rows), *own])
    Xu = np.column_stack([Xr, *other])

    def rss(X: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        r = Y - X @ coef
        return float(r @ r)

    rss_r, rss_u = rss(Xr), rss(Xu)
    dof = rows - Xu.shape[1]
    if rss_u <= 0 or dof <= 0:
        return float("nan")
    f = ((rss_r - rss_u) / lags) / (rss_u / dof)
    return float(stats.f.sf(f, lags, dof))


def driver_betas(stock: pd.Series, drivers: pd.DataFrame) -> dict[str, float]:
    """Regression of the stock's daily return on yesterday's Brent and USD/PKR returns and
    today's KSE-100 return. Returns beta and t statistic per driver, and R²."""
    X = pd.DataFrame(
        {
            "brent_lag1": drivers["brent"].shift(1),
            "usd_pkr_lag1": drivers["usd_pkr"].shift(1),
            "kse100": drivers["kse100"],
        }
    )
    data = pd.concat([stock.rename("y"), X], axis=1).dropna()
    if len(data) < 60:
        return {}
    y = data["y"].to_numpy()
    M = np.column_stack([np.ones(len(data)), data[X.columns].to_numpy()])
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    resid = y - M @ coef
    dof = len(y) - M.shape[1]
    s2 = float(resid @ resid) / dof
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(M.T @ M)))
    out: dict[str, float] = {}
    for i, name in enumerate(X.columns, start=1):
        out[f"beta_{name}"] = float(coef[i])
        out[f"t_{name}"] = float(coef[i] / se[i]) if se[i] > 0 else float("nan")
    tss = float(((y - y.mean()) ** 2).sum())
    out["r2"] = float(1 - (resid @ resid) / tss) if tss > 0 else float("nan")
    return out


def oil_money_study(
    closes: dict[str, pd.Series],
    macro: pd.DataFrame,
    max_lag: int = 5,
    window: int = 252,
) -> dict[str, pd.DataFrame]:
    """Tables for the study, each keyed by stock.

    - ``summary``: daily and weekly correlation with Brent, USD/PKR and Brent in rupees,
      regression betas, and Granger p-values both ways.
    - ``lead_lag``: correlation of today's stock return with Brent's return `lag`
      sessions earlier (positive lag = Brent first), lags -max_lag..max_lag.
    - ``rolling``: rolling `window`-session correlation with Brent.
    """
    drv = macro_drivers(macro)
    if drv.empty:
        return {"summary": pd.DataFrame(), "lead_lag": pd.DataFrame(), "rolling": pd.DataFrame()}
    drv_r = _returns(drv)
    summary: list[dict[str, Any]] = []
    lead: list[dict[str, Any]] = []
    rolling: dict[str, pd.Series] = {}
    for sym, c in closes.items():
        if c is None or c.empty:
            continue
        sr = np.log(c.astype(float)).diff().rename(sym)
        both = pd.concat([sr, drv_r], axis=1).dropna()
        if len(both) < 120:
            continue
        weekly = np.log(pd.concat([c.rename(sym), drv], axis=1).dropna()).diff(5).iloc[5::5]
        row: dict[str, Any] = {"symbol": sym, "sessions": len(both)}
        row["start"] = both.index[0]
        row["end"] = both.index[-1]
        for d in ("brent", "usd_pkr", "brent_pkr"):
            row[f"corr_{d}"] = float(both[sym].corr(both[d]))
            row[f"corr_{d}_lag1"] = float(both[sym].corr(both[d].shift(1)))
            row[f"weekly_corr_{d}"] = float(weekly[sym].corr(weekly[d]))
        row.update(driver_betas(sr, drv_r))
        y, x = both[sym].to_numpy(), both["brent"].to_numpy()
        ps = [_granger_p(y, x, k) for k in range(1, max_lag + 1)]
        ps_rev = [_granger_p(x, y, k) for k in range(1, max_lag + 1)]
        row["granger_brent_to_stock_p"] = float(np.nanmin(ps)) if np.isfinite(ps).any() else np.nan
        row["granger_stock_to_brent_p"] = (
            float(np.nanmin(ps_rev)) if np.isfinite(ps_rev).any() else np.nan
        )
        summary.append(row)
        for lag in range(-max_lag, max_lag + 1):
            lead.append(
                {"symbol": sym, "lag": lag, "corr": float(both[sym].corr(both["brent"].shift(lag)))}
            )
        rolling[sym] = both[sym].rolling(window).corr(both["brent"]).dropna()
    return {
        "summary": pd.DataFrame(summary),
        "lead_lag": pd.DataFrame(lead),
        "rolling": pd.DataFrame(rolling),
    }


def oil_money_backtest(
    stock: pd.Series,
    macro: pd.DataFrame,
    symbol: str = "STOCK",
    formation: int = 126,
    z_window: int = 40,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    max_hold: int = 30,
    split_date: Optional[dt.date] = None,
) -> PairRun:
    """Hold the stock when it is `entry_z` below the price Brent in rupees implies (from
    a trailing regression), until the gap closes. Uses yesterday's Brent, so nothing is
    acted on before it is known. The rule never buys Brent itself: "pos_b" is always 0,
    and buy-and-hold of the stock is the benchmark."""
    drv = macro_drivers(macro)
    if drv.empty:
        raise ValueError("No macro data: run the macro update first.")
    oil = drv["brent_pkr"].shift(1).dropna()
    run = pair_backtest(
        stock,
        oil,
        names=(symbol, "Brent in PKR"),
        formation=formation,
        z_window=z_window,
        entry_z=entry_z,
        exit_z=exit_z,
        max_hold=max_hold,
        split_date=split_date,
        long_legs=("a",),
        benchmark="a",
    )
    return run
