"""Split a backtest into an early ("in-sample") and a later ("out-of-sample") period.

Rules are usually tuned by looking at the whole history, so a strategy can look good
just because it was fitted to that history. Reporting the later period on its own,
next to buy-and-hold over the same sessions, shows whether the edge held up on data
the rules were not tuned on. With many strategies tried, only trust results that hold
in the later period.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import pandas as pd

DEFAULT_OOS_FRACTION = 0.3


def default_split_date(
    dates: Iterable[Any], oos_fraction: float = DEFAULT_OOS_FRACTION
) -> Optional[dt.date]:
    """First session of the last `oos_fraction` of the sessions (None if too few)."""
    days = sorted(pd.to_datetime(pd.Series(list(dates))).dt.date.unique())
    if len(days) < 10 or not 0.0 < oos_fraction < 1.0:
        return None
    return days[int(len(days) * (1.0 - oos_fraction))]


@dataclass(frozen=True)
class PeriodStats:
    """Performance over one stretch of an equity curve."""

    start: Optional[dt.date]
    end: Optional[dt.date]
    sessions: int
    total_return: float
    max_drawdown: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "sessions": self.sessions,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
        }


def period_stats(
    equity_curve: pd.DataFrame,
    start: Optional[dt.date],
    end: Optional[dt.date],
    initial_cash: float,
) -> PeriodStats:
    """Return and drawdown for sessions in [start, end), measured from the equity at
    the close before `start` (or `initial_cash` when the period opens the curve)."""
    if equity_curve is None or equity_curve.empty:
        return PeriodStats(start, end, 0, 0.0, 0.0)
    days = pd.to_datetime(equity_curve["trade_date"]).dt.date
    equity = equity_curve["total_equity"].astype(float)
    mask = pd.Series(True, index=equity_curve.index)
    if start is not None:
        mask &= days >= start
    if end is not None:
        mask &= days < end
    if not mask.any():
        return PeriodStats(start, end, 0, 0.0, 0.0)
    first = int(mask.to_numpy().argmax())
    base = float(equity.iloc[first - 1]) if first > 0 else float(initial_cash)
    seg = pd.concat([pd.Series([base]), equity[mask]], ignore_index=True)
    drawdown = float((seg / seg.cummax() - 1.0).min())
    return PeriodStats(
        start=days[mask].iloc[0],
        end=days[mask].iloc[-1],
        sessions=int(mask.sum()),
        total_return=float(seg.iloc[-1] / base - 1.0) if base > 0 else 0.0,
        max_drawdown=drawdown,
    )


def split_summary(
    strategy_curve: pd.DataFrame,
    benchmark_curve: pd.DataFrame,
    initial_cash: float,
    split_date: Optional[dt.date] = None,
    trade_entry_dates: Iterable[Any] = (),
    oos_fraction: float = DEFAULT_OOS_FRACTION,
) -> dict[str, Any]:
    """Early vs later period for a strategy and its buy-and-hold benchmark.

    Keys: split_date, early_return, early_bh_return, early_trades, later_return,
    later_bh_return, later_trades, later_max_drawdown, later_bh_max_drawdown,
    later_beats_bh. Returns an empty dict when the curve is too short to split.
    """
    if strategy_curve is None or strategy_curve.empty:
        return {}
    split = split_date or default_split_date(strategy_curve["trade_date"], oos_fraction)
    if split is None:
        return {}
    s_early = period_stats(strategy_curve, None, split, initial_cash)
    s_late = period_stats(strategy_curve, split, None, initial_cash)
    b_early = period_stats(benchmark_curve, None, split, initial_cash)
    b_late = period_stats(benchmark_curve, split, None, initial_cash)
    if s_late.sessions == 0 or s_early.sessions == 0:
        return {}
    entries = pd.to_datetime(pd.Series(list(trade_entry_dates), dtype=object)).dt.date
    return {
        "split_date": split,
        "early_return": s_early.total_return,
        "early_bh_return": b_early.total_return,
        "early_trades": int((entries < split).sum()),
        "later_return": s_late.total_return,
        "later_bh_return": b_late.total_return,
        "later_trades": int((entries >= split).sum()),
        "later_max_drawdown": s_late.max_drawdown,
        "later_bh_max_drawdown": b_late.max_drawdown,
        "later_beats_bh": s_late.total_return > b_late.total_return,
    }
