"""PSX daily price limits ("upper lock" and "lower lock").

PSX does not let a share trade further from the previous close than a set limit. The
limit was 7.5% (or Re 1, whichever is larger) until 24 May 2024. PSX then raised it by
0.5 points every second Monday, and it has been 10% (or Re 1) since 22 July 2024.
Schedule: PSX notice of 21 May 2024,
https://propakistani.pk/2024/05/21/psx-set-to-increase-stock-price-circuit-breakers-from-next-week/
"""

import datetime
from typing import Any

import numpy as np
import pandas as pd

# (first session the limit applied, limit as a fraction of the previous close)
LIMIT_STEPS: tuple[tuple[datetime.date, float], ...] = (
    (datetime.date(1900, 1, 1), 0.075),
    (datetime.date(2024, 5, 27), 0.080),
    (datetime.date(2024, 6, 10), 0.085),
    (datetime.date(2024, 6, 24), 0.090),
    (datetime.date(2024, 7, 8), 0.095),
    (datetime.date(2024, 7, 22), 0.100),
)
MIN_LIMIT_PKR = 1.0
CURRENT_LIMIT = LIMIT_STEPS[-1][1]

# Prices are quoted to the paisa, so the limit price itself is rounded.
_PAISA_TOLERANCE = 0.011
_RELATIVE_TOLERANCE = 5e-5
# A move this much past the limit cannot be a normal session (bonus issue, wrong data).
_BEYOND_LIMIT = 0.005


def limit_fraction(day: Any) -> float:
    """The daily limit in force on ``day``, as a fraction of the previous close."""
    when = pd.Timestamp(day).date()
    return [pct for start, pct in LIMIT_STEPS if start <= when][-1]


def _limit_series(days: pd.Series) -> np.ndarray:
    when = pd.to_datetime(days).to_numpy().astype("datetime64[D]")
    starts = np.array([np.datetime64(start) for start, _ in LIMIT_STEPS])
    pcts = np.array([pct for _, pct in LIMIT_STEPS])
    return np.asarray(pcts[np.searchsorted(starts, when, side="right") - 1], dtype=float)


def mark_price_locks(df: pd.DataFrame) -> pd.DataFrame:
    """Set ``is_upper_lock`` / ``is_lower_lock`` for sessions that closed at the limit.

    A session is locked when it closed at the limit price and nothing traded beyond the
    close: at the end of the day only buyers were left (upper) or only sellers (lower).
    Prices are the raw traded ones, oldest first. On the day of a split or bonus issue
    the previous close is put on the new basis first. Without ``trade_date`` today's
    limit is used.
    """
    if df.empty or "close" not in df.columns:
        return df
    out = df.copy()
    close = out["close"].astype(float)
    prev = close.shift(1)
    if "split_ratio" in out.columns:
        prev = prev / out["split_ratio"].fillna(1.0).astype(float).replace(0.0, 1.0)
    pct = (
        _limit_series(out["trade_date"])
        if "trade_date" in out.columns
        else np.full(len(out), CURRENT_LIMIT)
    )
    limit = np.maximum(prev * pct, MIN_LIMIT_PKR)
    move = close - prev
    slack = _PAISA_TOLERANCE + _RELATIVE_TOLERANCE * prev
    at_limit = (move.abs() >= limit - slack) & (
        move.abs() <= limit + slack + _BEYOND_LIMIT * prev
    )
    high = out["high"].astype(float) if "high" in out.columns else close
    low = out["low"].astype(float) if "low" in out.columns else close
    out["is_upper_lock"] = (at_limit & (move > 0) & (high <= close + slack)).astype(bool)
    out["is_lower_lock"] = (at_limit & (move < 0) & (low >= close - slack)).astype(bool)
    return out
