"""Detect splits and bonus issues that price sources leave out, and back-adjust for them.

SCSTrade and the PSX Data Portal report raw traded prices with `split_ratio = 1.0` and
`adjusted_close = close`, so a 1:5 split looks like an 80% crash. A PSX stock cannot
move more than about 10% in one session (circuit breakers), so an opening gap of more
than `MAX_SESSION_GAP` from the previous close can only be a corporate action. These
helpers record such gaps as `split_ratio` (shares after / shares before) so the
standard backward adjustment in `compute_continuous_adjusted_close` handles them.

Small bonus issues (for example 10%) leave gaps inside the normal daily range, so they
cannot be inferred. Recorded actions (`processing.known_actions`, fetched from Yahoo
Finance or entered by hand) fill that gap: each recorded split or bonus is pinned to the
session whose opening gap matches it, and recorded cash dividends set
`dividend_amount`, so `adjusted_close` becomes a total-return series.
"""

import datetime as dt
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

from psx_predictor.price_limits import mark_price_locks

MAX_SESSION_GAP = 0.30
# Usual PSX split and bonus ratios (shares after / shares before). A detected ratio
# snaps to the nearest one within SNAP_TOLERANCE; the gap also holds that session's
# real price move, so the raw ratio is rarely exact.
COMMON_RATIOS: tuple[float, ...] = (
    1.1,
    1.125,
    1.15,
    1.2,
    1.25,
    1.3,
    4 / 3,
    1.4,
    1.5,
    1.6,
    1.75,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    10.0,
)
SNAP_TOLERANCE = 0.06


def _snap_ratio(raw: float) -> float:
    candidates = [*COMMON_RATIOS, *(1.0 / r for r in COMMON_RATIOS)]
    best = min(candidates, key=lambda r: abs(r / raw - 1.0))
    return best if abs(best / raw - 1.0) <= SNAP_TOLERANCE else raw


def infer_split_ratios(
    df: pd.DataFrame,
    max_gap: float = MAX_SESSION_GAP,
    explained: Optional[set[int]] = None,
) -> tuple[pd.DataFrame, list[tuple[Any, float]]]:
    """Fill `split_ratio` for sessions whose open gaps beyond what PSX allows.

    The ratio is previous close / open (5.0 for a 1:5 split, 1.25 for a 25% bonus),
    snapped to a clean fraction when close to one. Sessions that already carry a
    split ratio from the source are left alone.

    Args:
        df: Chronologically sorted daily prices with 'trade_date', 'open', 'close'.
        max_gap: Smallest opening gap (as a fraction) treated as a corporate action.
        explained: Row positions whose gap has a known cause (a very large dividend).

    Returns:
        (copy of df with `split_ratio` filled, list of (trade_date, ratio) found).
    """
    out = df.copy()
    if out.empty or "close" not in out.columns:
        return out, []
    if "split_ratio" not in out.columns:
        out["split_ratio"] = 1.0
    out["split_ratio"] = out["split_ratio"].fillna(1.0).astype(float)

    open_px = out["open"] if "open" in out.columns else out["close"]
    open_px = open_px.fillna(out["close"]).astype(float)
    prev_close = out["close"].astype(float).shift(1)
    gap = open_px / prev_close
    known = (out["split_ratio"] - 1.0).abs() > 1e-4
    hits = out.index[((gap < 1.0 - max_gap) | (gap > 1.0 / (1.0 - max_gap))) & ~known & gap.notna()]
    events: list[tuple[Any, float]] = []
    skip = {out.index[i] for i in explained or set()}
    for idx in hits:
        if idx in skip:
            continue
        raw = float(prev_close.loc[idx] / open_px.loc[idx])
        if not np.isfinite(raw) or raw <= 0:
            continue
        ratio = _snap_ratio(raw)
        out.at[idx, "split_ratio"] = ratio
        events.append((out.at[idx, "trade_date"], ratio))
    return out, events


# A recorded split is pinned to the session (within this many of the recorded date)
# whose opening gap best matches its ratio; Yahoo's dates can be a week early.
PIN_WINDOW_SESSIONS = 10
# Largest |log(gap / ratio)| still accepted as the action's gap (a normal day moves the
# open by a few percent on top of the adjustment).
PIN_TOLERANCE = 0.06
# A recorded dividend above this share of the previous close is treated as bad data,
# unless the opening gap of that session shows it was really paid.
MAX_DIVIDEND_YIELD = 0.30
# How far the open may sit from (previous close - dividend) for the dividend to count as
# the cause of the gap: one session's price limit plus rounding.
DIVIDEND_GAP_TOLERANCE = 0.12


def _session_dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["trade_date"]).dt.date


def apply_known_splits(
    df: pd.DataFrame, known: pd.DataFrame
) -> tuple[pd.DataFrame, list[tuple[Any, float]], list[str]]:
    """Set `split_ratio` for recorded splits and bonus issues.

    Each one is pinned to the session within PIN_WINDOW_SESSIONS of its recorded date
    whose opening gap (previous close / open) is closest to the ratio; when no gap is
    close enough, the first session on or after the recorded date is used.

    Returns (copy of df, list of (trade_date, ratio) newly set, notes).
    """
    out = df.copy()
    if "split_ratio" not in out.columns:
        out["split_ratio"] = 1.0
    out["split_ratio"] = out["split_ratio"].fillna(1.0).astype(float)
    events: list[tuple[Any, float]] = []
    notes: list[str] = []
    if out.empty or known is None or known.empty:
        return out, events, notes
    splits = known[known["kind"] == "split"]
    if splits.empty:
        return out, events, notes

    dates = _session_dates(out)
    first, last = dates.iloc[0], dates.iloc[-1]
    open_px = (out["open"] if "open" in out.columns else out["close"]).fillna(out["close"])
    gap = out["close"].astype(float).shift(1) / open_px.astype(float)
    for _, ev in splits.iterrows():
        ratio = float(ev["value"])
        day = ev["ex_date"]
        if (
            not np.isfinite(ratio)
            or ratio <= 0
            or day <= first
            or day > last + dt.timedelta(days=7)
        ):
            continue
        after = np.flatnonzero((dates >= day).to_numpy())
        if len(after) == 0:
            continue
        p0 = int(after[0])
        lo, hi = max(1, p0 - PIN_WINDOW_SESSIONS), min(len(out) - 1, p0 + PIN_WINDOW_SESSIONS)
        window = list(range(lo, hi + 1))
        # Already recorded (by an earlier run or by gap inference) somewhere near: done.
        if any(abs(out["split_ratio"].iat[j] / ratio - 1.0) < 0.02 for j in window):
            continue
        # A ratio near this one stored earlier (e.g. 8.5 measured from a gap whose
        # session also moved, for a 9:1 split): the same action, so use the record's
        # clean ratio on that session.
        near = [
            j
            for j in window
            if abs(out["split_ratio"].iat[j] - 1.0) > 1e-4
            and abs(np.log(out["split_ratio"].iat[j] / ratio)) <= 0.15
        ]
        if near:
            idx = near[0]
            out.iat[idx, out.columns.get_loc("split_ratio")] = ratio
            events.append((out["trade_date"].iat[idx], ratio))
            continue
        errs = {
            j: abs(np.log(gap.iat[j] / ratio))
            for j in window
            if np.isfinite(gap.iat[j])
            and gap.iat[j] > 0
            and abs(out["split_ratio"].iat[j] - 1.0) <= 1e-4
        }
        best = min(errs, key=lambda j: errs[j]) if errs else None
        if best is not None and errs[best] <= PIN_TOLERANCE:
            idx = best
        else:
            idx = p0
            notes.append(
                f"No price gap matched the recorded x{ratio:g} action of {day}; "
                f"applied it on {dates.iat[p0]}."
            )
        out.iat[idx, out.columns.get_loc("split_ratio")] = ratio
        events.append((out["trade_date"].iat[idx], ratio))
    return out, events, notes


def undo_dividend_gaps(
    df: pd.DataFrame, known: pd.DataFrame, max_gap: float = MAX_SESSION_GAP
) -> tuple[pd.DataFrame, set[int]]:
    """Find gaps that a very large recorded dividend explains, and clear any guessed split.

    A Rs 10 dividend on a Rs 27 share opens 37% lower, which looks like a split when only
    prices are known. Sessions with a recorded split nearby are left alone.

    Returns (copy of df with those sessions back at split ratio 1, their row positions).
    """
    out = df.copy()
    found: set[int] = set()
    if out.empty or known is None or known.empty or "split_ratio" not in out.columns:
        return out, found
    divs = known[known["kind"] == "dividend"]
    split_days = [d for d in known.loc[known["kind"] == "split", "ex_date"]]
    dates = _session_dates(out)
    close = out["close"].astype(float).to_numpy()
    opens = (out["open"] if "open" in out.columns else out["close"]).fillna(out["close"])
    open_px = opens.astype(float).to_numpy()
    ratios = out["split_ratio"].fillna(1.0).astype(float).to_numpy().copy()
    for _, ev in divs.iterrows():
        day = ev["ex_date"]
        if day <= dates.iloc[0] or day > dates.iloc[-1]:
            continue
        if any(abs((day - s).days) <= PIN_WINDOW_SESSIONS for s in split_days):
            continue
        i = int(np.flatnonzero((dates >= day).to_numpy())[0])
        amount = float(ev["value"])
        if str(ev.get("basis", "")) == "current" and i + 1 < len(ratios):
            amount *= float(np.prod(ratios[i + 1 :]))
        prev = close[i - 1]
        if not (0 < amount < prev) or open_px[i] / prev > 1.0 - max_gap:
            continue
        if abs(open_px[i] / (prev - amount) - 1.0) <= DIVIDEND_GAP_TOLERANCE:
            ratios[i] = 1.0
            found.add(i)
    out["split_ratio"] = ratios
    return out, found


def apply_known_dividends(
    df: pd.DataFrame, known: pd.DataFrame, confirmed: Optional[set[int]] = None
) -> tuple[pd.DataFrame, int]:
    """Set `dividend_amount` (PKR per share as traded that day) for recorded dividends.

    Yahoo divides old dividends by every later split, so a "current" basis amount is
    multiplied back by the splits recorded on or after its date. ``confirmed`` holds row
    positions whose opening gap proves an unusually large dividend. Returns
    (copy of df, number of sessions whose dividend changed).
    """
    out = df.copy()
    if "dividend_amount" not in out.columns:
        out["dividend_amount"] = 0.0
    out["dividend_amount"] = out["dividend_amount"].fillna(0.0).astype(float)
    if out.empty or known is None or known.empty:
        return out, 0
    divs = known[known["kind"] == "dividend"]
    if divs.empty:
        return out, 0
    dates = _session_dates(out)
    first, last = dates.iloc[0], dates.iloc[-1]
    splits = (
        out["split_ratio"].fillna(1.0).astype(float).to_numpy()
        if "split_ratio" in out
        else np.ones(len(out))
    )
    # later_splits[i] = product of split ratios on sessions i..end
    later_splits = np.cumprod(splits[::-1])[::-1]
    close = out["close"].astype(float).to_numpy()
    target = np.zeros(len(out))
    for _, ev in divs.iterrows():
        day = ev["ex_date"]
        if day <= first or day > last:
            continue
        i = int(np.flatnonzero((dates >= day).to_numpy())[0])
        amount = float(ev["value"])
        if str(ev.get("basis", "")) == "current":
            amount *= float(later_splits[i])
        prev = close[i - 1]
        if (
            not np.isfinite(amount)
            or amount <= 0
            or prev <= 0
            or amount >= prev
            or (amount / prev > MAX_DIVIDEND_YIELD and i not in (confirmed or set()))
        ):
            continue
        target[i] += amount
    current = out["dividend_amount"].to_numpy()
    recorded = target > 0
    changed = int((np.abs(current[recorded] - target[recorded]) > 1e-6).sum())
    current = np.where(recorded, target, current)
    out["dividend_amount"] = current
    return out, changed


def apply_corporate_actions(
    df: pd.DataFrame,
    max_gap: float = MAX_SESSION_GAP,
    known: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, list[tuple[Any, float]]]:
    """Apply recorded and inferred corporate actions, then recompute `adjusted_close`.

    1. Recorded splits/bonus issues (``known``; by default read for the frame's symbol
       from `processing.known_actions`) are pinned to their price gaps.
    2. Remaining opening gaps beyond what PSX allows are inferred as splits, except where
       a very large recorded dividend explains the gap.
    3. Recorded cash dividends set `dividend_amount`.
    4. Sessions that closed at the daily price limit are marked again from the raw prices.

    Raw open/high/low/close stay as traded; only `split_ratio`, `dividend_amount`,
    `adjusted_close` and the lock flags change. Safe to run repeatedly: nothing is applied
    twice. Returns the frame and the splits newly set as (trade_date, ratio). The number of
    dividends changed and any notes are in ``df.attrs["dividends_set"]`` and
    ``df.attrs["action_notes"]``.
    """
    from psx_predictor.processing.pipeline import compute_continuous_adjusted_close

    if df.empty or "close" not in df.columns:
        return df.copy(), []
    work = df.copy()
    if "trade_date" in work.columns and not work["trade_date"].is_monotonic_increasing:
        work = work.sort_values("trade_date").reset_index(drop=True)
    use_recorded = os.environ.get("PSX_KNOWN_ACTIONS", "1") != "0"
    if known is None and use_recorded and "symbol" in work.columns and "trade_date" in work:
        from psx_predictor.processing.known_actions import load_known_actions

        known = load_known_actions(str(work["symbol"].iloc[0]))
    events: list[tuple[Any, float]] = []
    notes: list[str] = []
    div_changes = 0
    paid: set[int] = set()
    if known is not None and not known.empty and "trade_date" in work.columns:
        work, events, notes = apply_known_splits(work, known)
        work, paid = undo_dividend_gaps(work, known, max_gap=max_gap)
    work, inferred = infer_split_ratios(work, max_gap=max_gap, explained=paid)
    events.extend(inferred)
    if known is not None and not known.empty and "trade_date" in work.columns:
        work, div_changes = apply_known_dividends(work, known, confirmed=paid)
    has_splits = ((work["split_ratio"] - 1.0).abs() > 1e-4).any()
    has_divs = "dividend_amount" in work.columns and (work["dividend_amount"].fillna(0) > 0).any()
    if has_splits or has_divs:
        work["adjusted_close"] = compute_continuous_adjusted_close(work)
    elif "adjusted_close" not in work.columns:
        work["adjusted_close"] = work["close"]
    if "trade_date" in work.columns:
        work = mark_price_locks(work)
    work.attrs["dividends_set"] = div_changes
    work.attrs["action_notes"] = notes
    return work, events


def adjusted_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Scale open/high/low/close onto the `adjusted_close` basis; volume inversely.

    Use this wherever bars are compared across time (indicators, backtests) so that a
    split does not show up as a crash. Rows without a usable factor keep raw values.
    """
    out = df.copy()
    if "adjusted_close" not in out.columns or "close" not in out.columns:
        return out
    close = out["close"].astype(float)
    factor = (out["adjusted_close"].astype(float) / close.replace(0.0, np.nan)).fillna(1.0)
    if np.allclose(factor.to_numpy(), 1.0):
        return out
    for col in ("open", "high", "low"):
        if col in out.columns:
            out[col] = out[col].astype(float) * factor
    out["close"] = close * factor
    if "volume" in out.columns:
        out["volume"] = out["volume"].astype(float) / factor
    return out
