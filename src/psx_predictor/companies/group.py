"""Earnings per share of the whole group, beside those of the company alone.

A company that owns others publishes two results: one for itself and one for the group. The
PSX company pages (figures.py) show only the first, and the two can point in opposite
directions. PSX's list of financial announcements has both. One request per daily run reads
the last six months of it for every company.

The list gives totals since the start of the financial year and no year-before number. The
quarters are worked out by subtraction, and the year before comes from the saved results or,
where these do not go back far enough, from a research file whose newest number agrees with
PSX.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional

import httpx
import pandas as pd
from bs4 import BeautifulSoup

from psx_predictor.companies.figures import number
from psx_predictor.companies.results import Period, financial_quarter, period_end
from psx_predictor.config.loader import load_config
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

URL = "https://www.psx.com.pk/psx/announcement/financial-announcements"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html",
}
TIMEOUT = 60.0

COLUMNS = ["company", "announced", "period_end", "scope", "eps"]
# Results older than this when announced are typing errors in the period.
OLDEST_RESULT_DAYS = 370

_ENDINGS = {"limited", "ltd", "limitedxd", "ltdxd", "xd", "xb", "xr"}
_DATE = re.compile(r"(\d{2})/(\d{2})/(20\d\d)")
_ONE_QUARTER = re.compile(r"^\s*(?:[1-4]\s*Q|Q\s*[1-4])", re.IGNORECASE)

# (last day of the quarter, earnings per share, growth in percent as written) of one file.
Quarters = list[tuple[dt.date, float, Optional[float]]]


class Earned(NamedTuple):
    """Earnings per share of one period and of the same period a year before."""

    eps: float
    before: Optional[float]


def same(a: float, b: float, share: float = 0.01) -> bool:
    """Equal apart from rounding."""
    return abs(a - b) <= max(0.016, share * abs(b))


def company_key(name: str) -> str:
    """A company name without its legal form, so that different spellings match."""
    words = re.sub(r"[^a-z0-9]+", " ", name.lower().replace("&", " and ")).split()
    while words and words[-1] in _ENDINGS:
        words.pop()
    return " ".join(words[1:] if words[:1] == ["the"] else words)


def _earnings(eps_text: str, profit_text: str) -> list[tuple[str, float]]:
    """(whose accounts, earnings per share) of one row; 'group', 'company' or '' if not said.

    Until November 2026 the profit carried (CS) for the group or (UCS) for the company.
    Since then the words stand in the EPS cell, cut short: 'lidated EPS = 64.07 - solidated
    EPS = 100.43' is what is left of "unconsolidated" and "consolidated".
    """
    marked = re.search(r"\((U?)CS\)", profit_text, re.IGNORECASE)
    said = "" if marked is None else "company" if marked.group(1) else "group"
    found = []
    for part in re.split(r"\s+-\s+", eps_text.strip()):
        words, _, value = part.rpartition("=")
        eps = number(value)
        if eps is None:
            continue
        cut = re.search(r"(\w*)lidated", words, re.IGNORECASE)
        scope = said
        if cut is not None:
            scope = "group" if cut.group(1).lower() in ("so", "conso") else "company"
        if (scope, eps) not in found:
            found.append((scope, eps))
    return found


def parse_announced(html: str) -> pd.DataFrame:
    """Every earnings-per-share number in PSX's list of financial announcements."""
    rows: list[list[Any]] = []
    announced: Optional[dt.date] = None
    for tr in BeautifulSoup(html, "html.parser").find_all("tr"):
        heading = tr.find("th")
        if heading is not None:
            try:
                text = heading.get_text(" ", strip=True)
                announced = dt.datetime.strptime(text, "%b %d, %Y").date()
            except ValueError:
                announced = None
            continue
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if announced is None or len(cells) < 7:
            continue
        match = _DATE.search(cells[2])
        if match is None:
            continue
        try:
            end = dt.date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
        except ValueError:
            continue
        if end.month % 3 or not 0 < (announced - end).days <= OLDEST_RESULT_DAYS:
            continue
        for scope, eps in _earnings(cells[6], f"{cells[5]} {cells[4]}"):
            rows.append([company_key(cells[0]), announced.isoformat(), end.isoformat(), scope, eps])
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(ignore_index=True)


def announced_file(paths: dict[str, Path]) -> Path:
    return paths["processed_companies"] / "announced_eps.parquet"


def load_announced(paths: dict[str, Path]) -> pd.DataFrame:
    """All saved numbers; an empty table before the first run."""
    file = announced_file(paths)
    return read_parquet(file) if file.exists() else pd.DataFrame(columns=COLUMNS)


def update_announced(paths: dict[str, Path], client: Optional[httpx.Client] = None) -> int:
    """Read the list once and keep what is new. Returns how many numbers were new."""
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    try:
        resp = client.get(URL, headers=HEADERS)
        resp.raise_for_status()
    finally:
        if own:
            client.close()
    fresh = parse_announced(resp.text)
    if fresh.empty:
        raise ValueError("PSX's list of financial announcements has no results in it")
    old = load_announced(paths)
    combined = fresh if old.empty else pd.concat([old, fresh], ignore_index=True)
    combined = combined.drop_duplicates().sort_values(["announced", "company"])
    if len(combined) > len(old):
        write_parquet_atomic(combined.reset_index(drop=True), announced_file(paths))
    return len(combined) - len(old)


class GroupEarnings:
    """Finds the group's earnings per share for a quarter or year of a company."""

    def __init__(
        self,
        announced: pd.DataFrame,
        figures: pd.DataFrame,
        names: dict[str, set[str]],
        research: Optional[dict[str, list[Quarters]]] = None,
    ) -> None:
        self._announced = {str(k): v for k, v in announced.groupby("company")}
        self._figures = {
            (r.symbol, r.kind, int(r.fiscal_year), int(r.quarter)): float(r.eps)
            for r in figures.itertuples(index=False)
            if pd.notna(r.eps)
        }
        self._names = names
        self._research = research or {}

    def _alone_total(self, symbol: str, year: int, quarter: int) -> Optional[float]:
        """What the company alone earned from the start of its year to this quarter."""
        if quarter == 4:
            return self._figures.get((symbol, "year", year, 4))
        parts = [self._figures.get((symbol, "quarter", year, q)) for q in range(1, quarter + 1)]
        known = [p for p in parts if p is not None]
        return sum(known) if len(known) == quarter else None

    def _group_total(self, symbol: str, year: int, quarter: int, year_end: int) -> Optional[float]:
        """What the group earned from the start of the year to this quarter."""
        end = period_end("quarter", year, quarter, year_end).isoformat()
        rows = [
            (str(r.announced), str(r.scope), float(r.eps))
            for name in self._names.get(symbol, set())
            for r in self._announced.get(name, pd.DataFrame(columns=COLUMNS)).itertuples()
            if r.period_end == end
        ]
        if not rows:
            return None
        # A corrected result replaces the first one.
        newest = max(day for day, _, _ in rows)
        numbers = [(scope, eps) for day, scope, eps in rows if day == newest]
        alone = self._alone_total(symbol, year, quarter)
        if alone is not None:
            # The words are sometimes swapped, so the number itself says whose accounts it is.
            others = [eps for _, eps in numbers if not same(eps, alone)]
            if others and len(others) < len(numbers):
                return others[0]
        named = [eps for s, eps in numbers if s == "group"]
        if named:
            return named[0]
        plain = [eps for s, eps in numbers if s == ""]
        only = len(plain) == len(numbers) == 1
        return plain[0] if only and alone is not None and not same(plain[0], alone) else None

    def totals(self, symbol: str, year_end: int) -> dict[tuple[int, int], float]:
        """Group earnings since the start of the year by (financial year, quarter)."""
        out: dict[tuple[int, int], float] = {}
        for name in self._names.get(symbol, set()):
            for end_text in self._announced.get(name, pd.DataFrame(columns=COLUMNS))["period_end"]:
                end = dt.date.fromisoformat(str(end_text))
                year, quarter = financial_quarter(end, year_end)
                total = self._group_total(symbol, year, quarter, year_end)
                if total is not None:
                    out[(year, quarter)] = total
        return out

    def _group(self, symbol: str, period: Period, year_end: int) -> Optional[float]:
        year, quarter = period.fiscal_year, period.quarter
        total = self._group_total(symbol, year, quarter, year_end)
        if total is None or period.kind == "year" or quarter == 1:
            return total
        before = self._group_total(symbol, year, quarter - 1, year_end)
        return None if before is None else round(total - before, 2)

    def _from_research(self, symbol: str, end: dt.date, eps: float) -> Optional[float]:
        """The year-before number of a research file that has the same newest number."""
        year_before = (end.year - 1, end.month)
        for quarters in self._research.get(symbol, []):
            now = next((q for q in quarters if q[0] == end), None)
            old = next((q for q in quarters if (q[0].year, q[0].month) == year_before), None)
            if now is None or old is None or not same(now[1], eps):
                continue
            growth = (now[1] / old[1] - 1) * 100 if old[1] > 0 else None
            if growth is None or now[2] is None or abs(growth - now[2]) <= 2:
                return old[1]
        return None

    def find(self, symbol: str, period: Period, year_end: int) -> Optional[Earned]:
        """The group's number for a period; None when PSX lists no separate one."""
        eps = self._group(symbol, period, year_end)
        if eps is None:
            return None
        alone = self._figures.get((symbol, period.kind, period.fiscal_year, period.quarter))
        earlier = period._replace(fiscal_year=period.fiscal_year - 1)
        before = self._group(symbol, earlier, year_end)
        if before is None and period.kind == "quarter":
            before = self._from_research(symbol, period.end, eps)
        if alone is not None and same(eps, alone):
            old = self._figures.get((symbol, period.kind, earlier.fiscal_year, period.quarter))
            if before is None or (old is not None and same(before, old)):
                return None
        return Earned(eps, before)


def _research_quarters(paths: dict[str, Path], symbols: Iterable[str]) -> dict[str, list[Quarters]]:
    """Quarterly earnings per share in the research files, newest file first."""
    from psx_predictor.research.store import ResearchStore

    wanted = set(symbols)
    out: dict[str, list[Quarters]] = {}
    for file in ResearchStore(research_dir=paths["root"] / "research").scan():
        if file.report is None or not file.is_valid or file.symbol not in wanted:
            continue
        quarters = [
            (e.period_end, float(e.eps_pkr), e.eps_yoy_pct)
            for e in file.report.earnings
            if e.period_end and e.eps_pkr is not None and _ONE_QUARTER.match(e.period)
        ]
        out.setdefault(file.symbol, []).append(quarters)
    return out


def load_group(paths: dict[str, Path], figures: pd.DataFrame) -> GroupEarnings:
    """Everything saved about group results, ready to look up."""
    announced = load_announced(paths)
    symbols = set(figures["symbol"]) if len(figures) else set()
    if announced.empty or not symbols:
        return GroupEarnings(pd.DataFrame(columns=COLUMNS), figures, {})
    names = {s.symbol: {company_key(s.name)} for s in load_config().stocks}
    file = paths["raw_announcements"] / "announcements.parquet"
    if file.exists():
        saved = read_parquet(file)[["symbol", "company_name"]].dropna().drop_duplicates()
        for row in saved.itertuples(index=False):
            names.setdefault(str(row.symbol), set()).add(company_key(str(row.company_name)))
    return GroupEarnings(announced, figures, names, _research_quarters(paths, symbols))
