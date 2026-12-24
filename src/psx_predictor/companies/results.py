"""What a company's results notice said: earnings per share against a year before.

PSX notices only say "Financial Results for the Quarter Ended ...". The numbers come from
the company page (see figures.py) and, for the whole group, from PSX's list of financial
announcements (see group.py). This module works out which quarter or year a notice is about,
puts these together and calls the result good or bad.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from collections import Counter
from typing import TYPE_CHECKING, Any, Iterable, NamedTuple, Optional

import pandas as pd

from psx_predictor.companies.figures import compared

if TYPE_CHECKING:
    from psx_predictor.companies.group import GroupEarnings

# Smaller changes of the earnings per share count as "about the same".
SAME_WITHIN = 0.05
# A group this close to the company alone can borrow the company's year-before comparison.
CLOSE_GROUP = 0.10
# Results come at least this many days after the period has ended.
SOONEST_RESULT_DAYS = 15

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS |= {name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}
_MONTHS["sept"] = 9
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATES = (
    (re.compile(rf"\b({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(20\d\d)\b"), "mdy"),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\.?\s*,?\s*(20\d\d)\b"), "dmy"),
    (re.compile(r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})[-./](\d{1,2})[-./](20\d\d)\b"), "dmy"),
)
_QUARTERS = (
    (3, r"\bnine[- ]months?\b|\b(?:3rd|third)[- ]quarter\b"),
    (2, r"\bhalf[- ]year(?:ly)?\b|\bsix[- ]months?\b|\b(?:2nd|second)[- ]quarter\b"),
    (1, r"\b(?:1st|first)[- ]quarter\b"),
    (4, r"\byear end(?:ed|ing)\b"),
)


class Period(NamedTuple):
    """One quarter or full year of a company's own financial year."""

    kind: str  # "year" or "quarter"
    fiscal_year: int
    quarter: int
    end: dt.date


class ResultNote(NamedTuple):
    """How good a result was: a score from -1 to 1 and one plain sentence."""

    score: float
    label: str
    text: str


def _date_in(text: str) -> Optional[dt.date]:
    for pattern, order in _DATES:
        match = pattern.search(text)
        if match is None:
            continue
        a, b, c = match.groups()
        year, month, day = {"mdy": (c, a, b), "dmy": (c, b, a), "ymd": (a, b, c)}[order]
        try:
            return dt.date(int(year), _MONTHS.get(month) or int(month), int(day))
        except ValueError:
            continue
    return None


def title_period(title: str) -> tuple[Optional[int], Optional[dt.date]]:
    """(quarter of the financial year, last day of the period) as far as the title says."""
    text = title.lower()
    quarter = next((q for q, pattern in _QUARTERS if re.search(pattern, text)), None)
    return quarter, _date_in(text)


def _month_end(year: int, month: int) -> dt.date:
    return dt.date(year, month, calendar.monthrange(year, month)[1])


def last_quarter_end(day: dt.date) -> dt.date:
    """The newest calendar quarter that had ended before `day`."""
    month = (day.month - 1) // 3 * 3
    return _month_end(day.year, month) if month else dt.date(day.year - 1, 12, 31)


def period_end(kind: str, fiscal_year: int, quarter: int, year_end: int) -> dt.date:
    """Last day of a period for a company whose financial year ends in month `year_end`."""
    back = 0 if kind == "year" else (4 - quarter) * 3
    month = year_end - back
    return _month_end(fiscal_year - (month < 1), month + 12 * (month < 1))


def financial_quarter(end: dt.date, year_end: int) -> tuple[int, int]:
    """(financial year, quarter) of a period that ends on this day."""
    return end.year + (end.month > year_end), 4 - ((year_end - end.month) % 12) // 3


def year_end_month(
    titles: Iterable[str], figures: Optional[pd.DataFrame] = None, today: Optional[dt.date] = None
) -> Optional[int]:
    """Month in which a company's financial year ends, from its notices or its figures."""
    votes: Counter[int] = Counter()
    for title in titles:
        quarter, end = title_period(title)
        if quarter and end and end.month % 3 == 0:
            votes[(end.month + 3 * (4 - quarter) - 1) % 12 + 1] += 1
    if votes:
        return votes.most_common(1)[0][0]
    if figures is None or figures.empty or today is None:
        return None
    # The newest quarter on the PSX page is the newest one that can have been reported.
    quarters = figures[figures["kind"] == "quarter"].sort_values(["fiscal_year", "quarter"])
    if quarters.empty:
        return None
    year, quarter = int(quarters["fiscal_year"].iloc[-1]), int(quarters["quarter"].iloc[-1])
    latest = today - dt.timedelta(days=SOONEST_RESULT_DAYS)
    ends = {m: period_end("quarter", year, quarter, m) for m in (3, 6, 9, 12)}
    known = {m: end for m, end in ends.items() if end <= latest}
    return max(known, key=lambda m: known[m]) if known else None


def notice_period(title: str, announced: dt.date, year_end: int) -> Period:
    """The quarter or year a results notice is about."""
    _, end = title_period(title)
    if end is None or end > announced or end.month % 3:
        end = last_quarter_end(announced)
    fiscal_year, quarter = financial_quarter(end, year_end)
    return Period("year" if quarter == 4 else "quarter", fiscal_year, quarter, end)


def _day(value: dt.date) -> str:
    return f"{value.day} {value:%b %Y}"


def describe(
    eps: float, before: Optional[float], kind: str, end: dt.date, who: str = ""
) -> ResultNote:
    """Good or bad, and by how much, from two earnings-per-share numbers."""
    span = f"the {kind} to {_day(end)}"
    start = f"Earned Rs {eps:,.2f}" if eps >= 0 else f"Lost Rs {-eps:,.2f}"
    if who:
        start = f"{who} {start[0].lower()}{start[1:]}"
    if before is None or pd.isna(before):
        return ResultNote(0.0, "NEUTRAL", f"{start} per share in {span}.")
    growth = (eps - before) / abs(before) if before else float((eps > 0) - (eps < 0))
    score = max(-1.0, min(1.0, growth))
    label = "NEUTRAL" if abs(score) < SAME_WITHIN else "POSITIVE" if score > 0 else "NEGATIVE"
    if eps > 0 and before > 0:
        if label == "NEUTRAL":
            versus = f"about the same as a year before (Rs {before:,.2f})"
        elif eps >= 3 * before:
            versus = f"{eps / before:.1f} times as much as a year before (Rs {before:,.2f})"
        else:
            more = "more" if growth > 0 else "less"
            versus = f"{abs(growth):.0%} {more} than a year before (Rs {before:,.2f})"
    else:
        was = "a loss" if before < 0 else "a profit"
        versus = f"after {was} of Rs {abs(before):,.2f} a year before"
    return ResultNote(round(score, 3), label, f"{start} per share in {span}, {versus}.")


def change_text(eps: float, before: Optional[float]) -> str:
    """'+53%', '12.8 times', 'was a loss': the change as a table shows it."""
    if before is None or pd.isna(before) or before == 0:
        return "—"
    if before < 0:
        return "was a loss" if eps >= 0 else "smaller loss" if eps > before else "larger loss"
    if eps < 0:
        return "now a loss"
    return f"{eps / before:.1f} times" if eps >= 3 * before else f"{eps / before - 1:+.0%}"


class Reading(NamedTuple):
    """The numbers of one result that count, and what they say."""

    accounts: str  # "Group" or "Company"
    eps: float
    before: Optional[float]
    alone: float  # the company without its subsidiaries
    note: ResultNote


def read_result(
    row: Any, period: Period, year_end: int, group: Optional[GroupEarnings] = None
) -> Reading:
    """Judge a result by the whole group where PSX lists it, else by the company alone.

    Shareholders own the group. Without a year-before number for the group the result gets no
    verdict, unless the group earned about the same as the company alone.
    """
    alone = float(row.eps)
    alone_before = None if pd.isna(row.eps_before) else float(row.eps_before)
    found = group.find(row.symbol, period, year_end) if group is not None else None
    close = found is not None and abs(found.eps - alone) <= CLOSE_GROUP * abs(alone)
    if found is None or (found.before is None and close):
        note = describe(alone, alone_before, period.kind, period.end)
        return Reading("Company", alone, alone_before, alone, note)
    note = describe(found.eps, found.before, period.kind, period.end, "The group")
    missing = " Its number of a year before is not known." if found.before is None else ""
    own = f"earned Rs {alone:,.2f}" if alone >= 0 else f"lost Rs {-alone:,.2f}"
    if alone_before is not None:
        was = "" if alone_before >= 0 else "a loss of "
        own += f" (a year before: {was}Rs {abs(alone_before):,.2f})"
    text = f"{note.text}{missing} The company alone {own}."
    return Reading("Group", found.eps, found.before, alone, note._replace(text=text))


def results_table(
    figures: pd.DataFrame,
    notices: pd.DataFrame,
    today: dt.date,
    symbols: Iterable[str],
    group: Optional[GroupEarnings] = None,
) -> pd.DataFrame:
    """Newest result of each company, best change first.

    `notices` needs `symbol`, `title`, `day` (date) and `is_result`. `announced` is empty
    when the results notice is older than the saved notices.
    """
    rows = []
    for symbol in symbols:
        table = compared(figures, symbol)
        if table.empty:
            continue
        own = notices[notices["symbol"] == symbol]
        year_end = year_end_month(own["title"], table, today)
        if year_end is None:
            continue
        table = table[table["eps"].notna()]
        if table.empty:
            continue
        newest = next(table.itertuples(index=False))
        kind, year, quarter = str(newest.kind), int(newest.fiscal_year), int(newest.quarter)
        end = period_end(kind, year, quarter, year_end)
        said = [
            row.day
            for row in own[own["is_result"]].itertuples(index=False)
            if notice_period(row.title, row.day, year_end).end == end
        ]
        read = read_result(newest, Period(kind, year, quarter, end), year_end, group)
        eps, before = read.eps, read.before
        rows.append(
            {
                "symbol": symbol,
                "announced": min(said) if said else None,
                "period_end": end,
                "kind": kind,
                "accounts": read.accounts,
                "eps": eps,
                "eps_before": before,
                "eps_alone": read.alone,
                "score": read.note.score,
                "label": read.note.label,
                "text": read.note.text,
                "change": change_text(eps, before),
                "growth": None if before is None else (eps - before) / abs(before or 1.0),
                "sales_change": newest.sales_change,
                "profit_change": newest.profit_change,
            }
        )
    out = pd.DataFrame(rows)
    return (
        out
        if out.empty
        else out.sort_values(["score", "growth"], ascending=False, ignore_index=True)
    )


def result_notes(
    figures: pd.DataFrame,
    notices: pd.DataFrame,
    today: dt.date,
    group: Optional[GroupEarnings] = None,
) -> dict[str, ResultNote]:
    """What each results notice said, by notice id, where the numbers are known."""
    notes: dict[str, ResultNote] = {}
    for symbol, own in notices.groupby("symbol"):
        table = compared(figures, str(symbol))
        if table.empty or not own["is_result"].any():
            continue
        year_end = year_end_month(own["title"], table, today)
        if year_end is None:
            continue
        known = {(r.kind, r.fiscal_year, r.quarter): r for r in table.itertuples(index=False)}
        for row in own[own["is_result"]].itertuples(index=False):
            period = notice_period(row.title, row.day, year_end)
            found = known.get((period.kind, period.fiscal_year, period.quarter))
            if found is not None and pd.notna(found.eps):
                notes[str(row.id)] = read_result(found, period, year_end, group).note
    return notes
