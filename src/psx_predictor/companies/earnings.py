"""Earnings per share of the last four quarters, for the group and for the company alone.

PSX gives a full year and some quarters. The missing pieces follow by arithmetic: a year less
its first quarter plus the new first quarter is the last twelve months. Where PSX leaves a gap,
a research file may fill it, but only one whose numbers agree with PSX and only for the
accounts (group or company) it agrees with.
"""

from __future__ import annotations

import datetime as dt
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Iterable, NamedTuple, Optional

import pandas as pd

from psx_predictor.companies.group import GroupEarnings, same
from psx_predictor.companies.results import CLOSE_GROUP, financial_quarter, period_end

GROUP, COMPANY = "Group", "Company"

Key = tuple[int, int]  # (financial year, quarter)

_QUARTER = re.compile(r"^\s*(?:[1-4]\s*Q|Q\s*[1-4])", re.IGNORECASE)
_TOTALS = (
    (2, re.compile(r"^\s*(?:1\s*H|H\s*1|6\s*M)", re.IGNORECASE)),
    (3, re.compile(r"^\s*9\s*M", re.IGNORECASE)),
    (4, re.compile(r"^\s*(?:FY|CY|MY)\s*\d", re.IGNORECASE)),
)


class Entry(NamedTuple):
    """One earnings-per-share number of a research file."""

    label: str  # as written, for example "1QFY27", "9MCY26" or "FY26"
    end: dt.date
    eps: float


class LastYear(NamedTuple):
    """Earnings per share over twelve months."""

    eps: float
    end: dt.date
    kind: str  # "last four quarters" or "last full year"
    from_research: bool  # a missing quarter came from a research file


@dataclass
class Earnings:
    """Known quarters and running totals of one set of accounts; the rest is worked out."""

    single: dict[Key, float] = field(default_factory=dict)
    total: dict[Key, float] = field(default_factory=dict)
    borrowed: set[tuple[str, Key]] = field(default_factory=set)

    def solve(self) -> None:
        """Fill in every quarter and total that follows from the known ones."""
        changed = True
        while changed:
            changed = False
            years = {y for y, _ in self.single} | {y for y, _ in self.total}
            for year in years:
                for q in range(1, 5):
                    now, last = (year, q), (year, q - 1)
                    before = 0.0 if q == 1 else self.total.get(last)
                    one, total = self.single.get(now), self.total.get(now)
                    if total is None and one is not None and before is not None:
                        self._put("total", now, before + one, ("single", now), ("total", last))
                    elif one is None and total is not None and before is not None:
                        self._put("single", now, total - before, ("total", now), ("total", last))
                    elif q > 1 and before is None and one is not None and total is not None:
                        self._put("total", last, total - one, ("total", now), ("single", now))
                    else:
                        continue
                    changed = True

    def _put(self, name: str, key: Key, value: float, *parts: tuple[str, Key]) -> None:
        getattr(self, name)[key] = round(value, 4)
        if any(part in self.borrowed for part in parts):
            self.borrowed.add((name, key))

    def borrow(self, name: str, key: Key, value: float) -> None:
        """Take a number from a research file where PSX has none."""
        if key not in getattr(self, name):
            getattr(self, name)[key] = value
            self.borrowed.add((name, key))
            self.solve()

    def leave_out(self, key: Key, eps: float) -> None:
        """Take an amount that was booked in quarter `key` out of every period it is in."""
        year, quarter = key
        if key in self.single:
            self.single[key] = round(self.single[key] - eps, 4)
        for q in range(quarter, 5):
            if (year, q) in self.total:
                self.total[(year, q)] = round(self.total[(year, q)] - eps, 4)

    def newest(self) -> Optional[Key]:
        return max({*self.single, *self.total}, default=None)

    def last_year(self, ends: dict[Key, dt.date]) -> Optional[LastYear]:
        """The last four quarters, or the last full year when a quarter is missing."""
        key = self.newest()
        if key is None:
            return None
        year, quarter = key
        parts = {("total", key)}
        eps = self.total.get(key)
        if quarter < 4 and eps is not None:
            rest = [(year - 1, q) for q in range(quarter + 1, 5)]
            whole, start = (year - 1, 4), (year - 1, quarter)
            if whole in self.total and start in self.total:
                eps += self.total[whole] - self.total[start]
                parts |= {("total", whole), ("total", start)}
            elif all(k in self.single for k in rest):
                eps += sum(self.single[k] for k in rest)
                parts |= {("single", k) for k in rest}
            else:
                eps = None
        if eps is not None:
            borrowed = bool(parts & self.borrowed)
            return LastYear(round(eps, 2), ends[key], "last four quarters", borrowed)
        full = max((k for k in self.total if k[1] == 4), default=None)
        if full is None:
            return None
        borrowed = ("total", full) in self.borrowed
        return LastYear(round(self.total[full], 2), ends[full], "last full year", borrowed)


def placed(entries: Iterable[Entry], year_end: int) -> list[tuple[str, Key, float]]:
    out = []
    for entry in entries:
        key = financial_quarter(entry.end, year_end)
        if entry.end.month % 3:
            continue
        if _QUARTER.match(entry.label):
            out.append(("single", key, entry.eps))
        elif any(q == key[1] and pattern.match(entry.label) for q, pattern in _TOTALS):
            out.append(("total", key, entry.eps))
    return out


def accounts_of(
    entries: Iterable[Entry], company: Earnings, group: Earnings, year_end: int
) -> Optional[str]:
    """Whether the numbers of a research file are the group's or the company's own.

    Only periods in which the two differ can tell. Without a group the company it is.
    """
    votes = {GROUP: 0, COMPANY: 0}
    known = 0
    for name, key, eps in placed(entries, year_end):
        alone, whole = getattr(company, name).get(key), getattr(group, name).get(key)
        if alone is None and whole is None:
            continue
        known += 1
        fits_alone = alone is not None and same(eps, alone, 0.02)
        fits_whole = whole is not None and same(eps, whole, 0.02)
        votes[COMPANY] += fits_alone and not fits_whole
        votes[GROUP] += fits_whole and not fits_alone
    if votes[GROUP] != votes[COMPANY]:
        return max(votes, key=lambda k: votes[k])
    return COMPANY if known and not group.total and not group.single else None


class Books(NamedTuple):
    """Both sets of accounts of one company."""

    company: Earnings
    group: Earnings
    ends: dict[Key, dt.date]
    year_end: int
    research_accounts: Optional[str]  # which of the two the newest research file uses

    def without(self, items: Iterable[tuple[Optional[str], dt.date, float]]) -> Books:
        """The same accounts without some one-time gains (+) and losses (-).

        Each item is (Group, Company or None for both, last day of its quarter, rupees per
        share). The published numbers stay as they are in this object.
        """
        out = deepcopy(self)
        for accounts, end, eps in items:
            key = financial_quarter(end, self.year_end)
            for name, book in ((GROUP, out.group), (COMPANY, out.company)):
                if accounts in (None, name):
                    book.leave_out(key, eps)
        return out

    def chosen(self) -> tuple[str, Optional[LastYear]]:
        """The accounts that count for a shareholder, and what they earned in twelve months.

        That is the group, unless PSX lists no separate one, or its last quarters are not
        known and it earned about the same as the company alone.
        """
        alone, whole = self.company.last_year(self.ends), self.group.last_year(self.ends)
        if whole is None or alone is None:
            return (GROUP, whole) if whole is not None else (COMPANY, alone)
        if whole.kind == "last four quarters":
            return GROUP, whole
        shared = [k for k in self.group.total if k in self.company.total]
        close = shared and all(
            same(self.group.total[k], self.company.total[k], CLOSE_GROUP) for k in shared
        )
        return (COMPANY, alone) if close else (GROUP, whole)


def restated(own: pd.DataFrame, splits: pd.DataFrame, ends: dict[Key, dt.date]) -> pd.Series:
    """Earnings per share in today's shares.

    PSX restates some periods after a split or bonus issue and leaves others as they were.
    The number of shares (profit divided by earnings per share) shows which ones: only a
    period whose share count differs from today's by about the splits since then is changed.
    `splits` has `date` and `ratio` (shares after for each share before).
    """
    eps = own["eps"].astype(float)
    shares = (own["profit"].astype(float) / eps).where(eps.abs() >= 0.1)
    known = shares.dropna()
    if splits.empty or known.empty:
        return eps
    order = own["fiscal_year"] * 10 + own["quarter"] + (own["kind"] == "year") * 0.5
    today = known[order[known.index].idxmax()]
    out = eps.copy()
    for i, count in known.items():
        key = (int(own.at[i, "fiscal_year"]), int(own.at[i, "quarter"]))
        factor = float(splits.loc[splits["date"] > ends[key], "ratio"].prod())
        if factor > 1.02 and abs(today / count / factor - 1.0) <= 0.12:
            out[i] = eps[i] / factor
    return out


def read_books(
    symbol: str,
    figures: pd.DataFrame,
    group: GroupEarnings,
    year_end: int,
    research: Iterable[list[Entry]] = (),
    splits: Optional[pd.DataFrame] = None,
) -> Books:
    """Everything known about a company's earnings per share.

    `research` holds the entries of its research files, newest file first.
    """
    company, whole = Earnings(), Earnings()
    own = figures[(figures["symbol"] == symbol) & figures["eps"].notna()]
    if splits is not None:
        periods = {(int(r.fiscal_year), int(r.quarter)) for r in own.itertuples()}
        own_ends = {k: period_end("quarter", k[0], k[1], year_end) for k in periods}
        own = own.assign(eps=restated(own, splits, own_ends))
    for r in own.itertuples(index=False):
        key = (int(r.fiscal_year), int(r.quarter))
        (company.total if r.kind == "year" else company.single)[key] = float(r.eps)
    whole.total.update(group.totals(symbol, year_end))
    company.solve()
    whole.solve()

    files = [list(entries) for entries in research]
    first = accounts_of(files[0], company, whole, year_end) if files else None
    for entries in files:
        accounts = accounts_of(entries, company, whole, year_end)
        target = {GROUP: whole, COMPANY: company}.get(accounts or "")
        if target is not None:
            for name, key, eps in placed(entries, year_end):
                target.borrow(name, key, eps)

    keys = {*company.single, *company.total, *whole.single, *whole.total}
    ends = {k: period_end("quarter", k[0], k[1], year_end) for k in keys}
    return Books(company, whole, ends, year_end, first)
