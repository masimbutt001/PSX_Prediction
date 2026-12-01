"""Monte Carlo risk cone, Value at Risk and a realised-volatility gauge.

Simulated paths resample blocks of the stock's own daily log returns (so fat tails and
short bursts of volatility carry over) and are clipped to PSX's daily price limit.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252
# PSX stops a stock moving more than about 10% in a session (circuit breakers).
DAILY_LIMIT = 0.10
CONE_PERCENTILES = (5, 25, 50, 75, 95)


def adjusted_closes(prices: pd.DataFrame, apply_actions: bool = True) -> pd.Series:
    """Adjusted (split, bonus and dividend) closes indexed by session date, oldest first."""
    if prices is None or prices.empty or "close" not in prices.columns:
        return pd.Series(dtype=float)
    df = prices.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df = df.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    df = df.reset_index(drop=True)
    if apply_actions:
        from psx_predictor.processing.corporate_actions import apply_corporate_actions

        if "symbol" not in df.columns:
            df["symbol"] = "ASSET"
        df, _ = apply_corporate_actions(df)
    col = "adjusted_close" if "adjusted_close" in df.columns else "close"
    out = df[col].astype(float).where(lambda s: s > 0)
    out.index = pd.Index(df["trade_date"], name="trade_date")
    return out.dropna()


def log_returns(closes: pd.Series) -> pd.Series:
    """Daily log returns, first session dropped."""
    return np.log(closes.astype(float)).diff().dropna()


@dataclass
class RiskCone:
    """Simulated price range over the next `horizon` sessions."""

    last_date: Optional[dt.date]
    last_price: float
    horizon: int
    paths: int
    sample_sessions: int
    dates: list[dt.date]
    bands: dict[int, np.ndarray]  # percentile -> price per future session
    var: dict[float, float]  # confidence -> loss as a fraction of the last price
    cvar: dict[float, float]  # confidence -> average loss beyond VaR
    prob_up: float
    end_returns: np.ndarray = field(repr=False)

    def summary(self) -> dict[str, Any]:
        """Flat numbers for tables and the CLI."""
        return {
            "last_date": self.last_date,
            "last_price": self.last_price,
            "horizon": self.horizon,
            "median_price": float(self.bands[50][-1]),
            "low_5": float(self.bands[5][-1]),
            "high_95": float(self.bands[95][-1]),
            "var_95": self.var.get(0.95, float("nan")),
            "cvar_95": self.cvar.get(0.95, float("nan")),
            "var_99": self.var.get(0.99, float("nan")),
            "prob_up": self.prob_up,
            "sample_sessions": self.sample_sessions,
        }


def _future_sessions(last: dt.date, n: int) -> list[dt.date]:
    days = pd.bdate_range(pd.Timestamp(last) + pd.Timedelta(days=1), periods=n)
    return [d.date() for d in days]


def simulate_paths(
    returns: np.ndarray,
    horizon: int,
    n_paths: int,
    block: int = 5,
    method: str = "bootstrap",
    seed: Optional[int] = 0,
) -> np.ndarray:
    """(n_paths, horizon) simulated daily log returns.

    ``bootstrap`` stitches together random blocks of `block` consecutive historical
    returns; ``normal`` draws from a normal with the sample mean and volatility. Each
    simulated day is clipped to PSX's daily limit.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < max(2 * block, 20):
        raise ValueError("Not enough return history to simulate.")
    rng = np.random.default_rng(seed)
    if method == "normal":
        sims = rng.normal(r.mean(), r.std(ddof=1), size=(n_paths, horizon))
    elif method == "bootstrap":
        block = max(1, min(block, horizon))
        n_blocks = -(-horizon // block)
        starts = rng.integers(0, len(r) - block + 1, size=(n_paths, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)
        sims = r[idx[:, :horizon]]
    else:
        raise ValueError(f"Unknown method {method!r}; use 'bootstrap' or 'normal'.")
    return np.clip(sims, np.log(1 - DAILY_LIMIT), np.log(1 + DAILY_LIMIT))


def var_cvar(end_returns: np.ndarray, confidence: float) -> tuple[float, float]:
    """Value at Risk and expected shortfall, as positive loss fractions (0.08 = 8%)."""
    simple = np.expm1(np.asarray(end_returns, dtype=float))
    cut = np.quantile(simple, 1.0 - confidence)
    tail = simple[simple <= cut]
    return float(max(-cut, 0.0)), float(max(-tail.mean(), 0.0)) if len(tail) else 0.0


def monte_carlo_cone(
    closes: pd.Series,
    horizon: int = 21,
    n_paths: int = 5000,
    lookback: int = 2 * TRADING_DAYS,
    method: str = "bootstrap",
    block: int = 5,
    seed: Optional[int] = 0,
    confidences: tuple[float, ...] = (0.95, 0.99),
) -> RiskCone:
    """Risk cone for the next `horizon` sessions from the last `lookback` sessions."""
    closes = closes.dropna().astype(float)
    if len(closes) < 60:
        raise ValueError("Need at least 60 sessions of prices for a risk cone.")
    rets = log_returns(closes).tail(lookback).to_numpy()
    sims = simulate_paths(rets, horizon, n_paths, block=block, method=method, seed=seed)
    cum = np.cumsum(sims, axis=1)
    last = float(closes.iloc[-1])
    prices = last * np.exp(cum)
    bands = {p: np.percentile(prices, p, axis=0) for p in CONE_PERCENTILES}
    end = cum[:, -1]
    var: dict[float, float] = {}
    cvar: dict[float, float] = {}
    for c in confidences:
        var[c], cvar[c] = var_cvar(end, c)
    last_date = closes.index[-1]
    last_d = pd.Timestamp(last_date).date()
    return RiskCone(
        last_date=last_d,
        last_price=last,
        horizon=horizon,
        paths=n_paths,
        sample_sessions=len(rets),
        dates=_future_sessions(last_d, horizon),
        bands=bands,
        var=var,
        cvar=cvar,
        prob_up=float((end > 0).mean()),
        end_returns=end,
    )


def var_backtest(
    closes: pd.Series,
    horizon: int = 21,
    lookback: int = 2 * TRADING_DAYS,
    confidence: float = 0.95,
    n_paths: int = 2000,
    seed: Optional[int] = 0,
) -> dict[str, Any]:
    """How often the real `horizon`-session loss was worse than the VaR forecast made
    at the start of the window, over back-to-back windows. A well-calibrated 95% VaR
    is breached about 5% of the time."""
    closes = closes.dropna().astype(float)
    rets = log_returns(closes).to_numpy()
    breaches = 0
    windows = 0
    for start in range(lookback, len(rets) - horizon + 1, horizon):
        hist = rets[start - lookback : start]
        sims = simulate_paths(hist, horizon, n_paths, seed=seed)
        v, _ = var_cvar(sims.sum(axis=1), confidence)
        realised = float(np.expm1(rets[start : start + horizon].sum()))
        windows += 1
        breaches += int(realised < -v)
    rate = breaches / windows if windows else float("nan")
    return {
        "windows": windows,
        "breaches": breaches,
        "breach_rate": rate,
        "expected": 1 - confidence,
    }


def realised_vol(
    closes: pd.Series, short: int = 20, long: int = 60, history: int = 3 * TRADING_DAYS
) -> dict[str, Any]:
    """Annualised realised volatility now, and where today's short-window volatility sits
    against the last `history` sessions (0 = calmest, 1 = most volatile).

    regime: "Calm" below the 25th percentile, "Stormy" above the 80th, else "Normal".
    """
    rets = log_returns(closes.dropna().astype(float))
    if len(rets) < long + 5:
        return {}
    ann = np.sqrt(TRADING_DAYS)
    rolling = rets.rolling(short).std() * ann
    hist = rolling.dropna().tail(history)
    now = float(rolling.iloc[-1])
    pct = float((hist < now).mean()) if len(hist) else float("nan")
    regime = "Calm" if pct < 0.25 else "Stormy" if pct > 0.80 else "Normal"
    return {
        "vol_short": now,
        "vol_long": float(rets.tail(long).std() * ann),
        "vol_1y": float(rets.tail(TRADING_DAYS).std() * ann),
        "percentile": pct,
        "regime": regime,
        "daily_move": now / ann,
        "short": short,
        "long": long,
        "history_sessions": len(hist),
        "history_min": float(hist.min()) if len(hist) else float("nan"),
        "history_max": float(hist.max()) if len(hist) else float("nan"),
        "rolling": rolling.dropna(),
    }
