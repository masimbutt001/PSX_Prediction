"""Which stocks need new research, and a request for each of them.

The daily run asks on its own when a stock has no research, when the company has published a
result since the last research, and when the research is older than two months. The requests
wait on the Requests page until someone does them; nothing is sent anywhere.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

import pandas as pd

from psx_predictor.companies.notices import load_notices
from psx_predictor.research.facts import StockFacts, official_numbers
from psx_predictor.research.requests import RequestQueue
from psx_predictor.research.store import ResearchFile

OLD_AFTER_DAYS = 60


class Due(NamedTuple):
    """A stock that needs new research."""

    symbol: str
    reason: str
    since: dt.date  # a request made after this day already covers it


def research_due(
    symbols: Iterable[str],
    files: Iterable[ResearchFile],
    notices: pd.DataFrame,
    facts: dict[str, StockFacts],
    today: dt.date,
) -> list[Due]:
    """Every stock that needs new research, with the reason in plain words."""
    newest: dict[str, ResearchFile] = {}
    for f in files:
        if f.is_valid and f.report is not None:
            known = newest.get(f.symbol)
            if known is None or f.report.research_date > _day(known):
                newest[f.symbol] = f
    out = []
    for symbol in symbols:
        due = _reason(symbol, newest.get(symbol), notices, facts.get(symbol), today)
        if due is not None:
            out.append(due)
    return out


def _day(file: ResearchFile) -> dt.date:
    return file.report.research_date if file.report is not None else dt.date.min


def _reason(
    symbol: str,
    file: Optional[ResearchFile],
    notices: pd.DataFrame,
    facts: Optional[StockFacts],
    today: dt.date,
) -> Optional[Due]:
    if file is None or file.report is None:
        since = today - dt.timedelta(days=OLD_AFTER_DAYS)
        return Due(symbol, "There is no research on this stock yet.", since)
    day = file.report.research_date
    results = notices[(notices["symbol"] == symbol) & notices["is_result"].astype(bool)]
    later = [d for d in results["day"] if d > day]
    if later:
        out = max(later)
        return Due(
            symbol,
            f"The company published a result on {out:%d %b %Y}, after the research of "
            f"{day:%d %b %Y}.",
            out - dt.timedelta(days=1),
        )
    covered = file.report.fundamentals.latest_period_end
    period = facts.newest_period if facts else None
    if covered is not None and period is not None and period.end > covered:
        return Due(
            symbol,
            f"The research of {day:%d %b %Y} misses the result to {period.end:%d %b %Y}.",
            day,
        )
    if (today - day).days > OLD_AFTER_DAYS:
        return Due(
            symbol,
            f"The research is {(today - day).days} days old.",
            day + dt.timedelta(days=OLD_AFTER_DAYS - 1),
        )
    return None


def queue_due(queue: RequestQueue, due: Iterable[Due], facts: dict[str, StockFacts]) -> list[Due]:
    """Make a request for each stock, unless one was made for the same reason already.

    That holds for a cancelled request too: whoever cancelled it does not want it.
    """
    asked: dict[str, dt.date] = {}
    busy: set[str] = set()
    for request in queue.list(refresh=True):
        if request.kind != "research":
            continue
        for symbol in request.symbols:
            asked[symbol] = max(asked.get(symbol, dt.date.min), request.created.date())
            if request.is_open:
                busy.add(symbol)
    made = []
    for item in due:
        if item.symbol in busy or asked.get(item.symbol, dt.date.min) > item.since:
            continue
        note = (
            f"{item.reason} Work out the earnings, the fair value and the rating again, and do "
            "not take them over from an earlier file."
        )
        known = facts.get(item.symbol)
        queue.add(
            "research", [item.symbol], note, numbers=official_numbers([known] if known else [])
        )
        made.append(item)
    return made


def refresh_requests(
    paths: dict[str, Path],
    symbols: Iterable[str],
    files: Iterable[ResearchFile],
    facts: dict[str, StockFacts],
    today: dt.date,
) -> list[Due]:
    """Look for stocks that need new research and queue what is missing."""
    due = research_due(symbols, files, load_notices(paths), facts, today)
    return queue_due(RequestQueue(paths["root"] / "research"), due, facts)
