"""Expected move around results announcements.

PSX has no traded options, so there is no implied volatility to read an expected move
from. Instead this measures how far the stock actually moved after its past results
notices, and compares that with an ordinary stretch of the same length and with what
today's realised volatility implies.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

# Only used for news stored before notices were sorted into results, meetings and reports.
RESULT_KEYWORDS: tuple[str, ...] = (
    "financial result",
    "financial statement",
    "half year",
    "half-year",
    "earnings",
    "profit after tax",
    " eps ",
)
# Notices that mention results but are not the results: the call for the board meeting
# comes about a week before, the printed report days or weeks after.
NOT_RESULTS = frozenset({"BOARD_MEETING", "REPORT_FILED", "ADMIN"})
RESULT_CATEGORIES = frozenset({"EARNINGS"})
# Mean absolute value of a standard normal: E|Z| = sqrt(2/pi).
_ABS_NORMAL = float(np.sqrt(2.0 / np.pi))


def results_dates(
    news: Optional[pd.DataFrame],
    symbol: str,
    keywords: Iterable[str] = RESULT_KEYWORDS,
    min_gap_days: int = 20,
) -> list[dt.date]:
    """Dates (Karachi time) of results notices for `symbol`, at most one per
    `min_gap_days` (news stories about the same results count once)."""
    if news is None or news.empty or "published_at" not in news.columns:
        return []
    kw = tuple(k.lower() for k in keywords)
    days: list[dt.date] = []
    for _, row in news.iterrows():
        syms = row.get("matched_symbols")
        sym_list = list(syms) if syms is not None and not isinstance(syms, str) else []
        if row.get("primary_symbol") != symbol and symbol not in sym_list:
            continue
        text = f" {row.get('headline', '')} {row.get('category', '')} ".lower()
        category = str(row.get("event_category", "")).upper()
        if category in NOT_RESULTS:
            continue
        is_event = category in RESULT_CATEGORIES
        if not is_event and not any(k in text for k in kw):
            continue
        ts = pd.to_datetime(row.get("published_at"), errors="coerce", utc=True)
        if pd.isna(ts):
            continue
        days.append(ts.tz_convert("Asia/Karachi").date())
    out: list[dt.date] = []
    for d in sorted(set(days)):
        if not out or (d - out[-1]).days >= min_gap_days:
            out.append(d)
    return out


def event_moves(closes: pd.Series, events: Iterable[dt.date], window: int = 3) -> pd.DataFrame:
    """Move from the close before each event to `window` sessions later (the event
    session included). Columns: event_date, session, move, abs_move."""
    c = closes.dropna().astype(float)
    if c.empty:
        return pd.DataFrame(columns=["event_date", "session", "move", "abs_move"])
    days = pd.Index([pd.Timestamp(d).date() for d in c.index])
    rows = []
    for ev in events:
        pos = int(days.searchsorted(ev))  # first session on or after the notice
        if pos < 1 or pos + window - 1 >= len(c):
            continue
        move = float(c.iloc[pos + window - 1] / c.iloc[pos - 1] - 1.0)
        rows.append({"event_date": ev, "session": days[pos], "move": move, "abs_move": abs(move)})
    return pd.DataFrame(rows, columns=["event_date", "session", "move", "abs_move"])


def expected_move(
    closes: pd.Series,
    events: Iterable[dt.date],
    window: int = 3,
    vol_window: int = 20,
    min_events: int = 3,
) -> dict[str, Any]:
    """Expected size of the move over `window` sessions from a results notice.

    - ``vol_move``: from today's `vol_window`-session volatility, E|move| for a normal
      day-to-day path (σ·√window·√(2/π)).
    - ``typical_move``: median absolute `window`-session move over the last two years.
    - ``results_move``: median absolute move after past results notices (None with
      fewer than `min_events`), and ``ratio`` = results_move / typical_move.
    """
    c = closes.dropna().astype(float)
    if len(c) < vol_window + window + 5:
        return {}
    r = np.log(c).diff().dropna()
    sigma = float(r.tail(vol_window).std())
    vol_move = float(np.expm1(sigma * np.sqrt(window) * _ABS_NORMAL))
    typical = float((c.pct_change(window).dropna().tail(504)).abs().median())
    moves = event_moves(c, events, window)
    last = float(c.iloc[-1])
    out: dict[str, Any] = {
        "window": window,
        "last_price": last,
        "vol_move": vol_move,
        "vol_move_rs": last * vol_move,
        "typical_move": typical,
        "events": len(moves),
        "results_move": None,
        "results_move_rs": None,
        "ratio": None,
        "up_share": None,
        "moves": moves,
    }
    if len(moves) >= min_events:
        med = float(moves["abs_move"].median())
        out.update(
            results_move=med,
            results_move_rs=last * med,
            ratio=med / typical if typical > 0 else None,
            up_share=float((moves["move"] > 0).mean()),
        )
    return out
