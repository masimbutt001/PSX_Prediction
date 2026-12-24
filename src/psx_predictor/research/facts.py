"""The numbers of each followed stock from official sources, in one place.

Earnings come from PSX (company page and results list), prices and dividends from the saved
tables, the Shariah ratios from the PSX notice. Only the book value and the cash come from the
research files, because PSX does not list them. Fair value and ranking build on this.

Gains and losses that will not come back, such as tax of earlier years given back, say nothing
about the next years. Where a file lists them, all earnings here are without them; `published`
and `books` keep the numbers of PSX.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from psx_predictor.companies.earnings import (
    COMPANY,
    GROUP,
    Books,
    Entry,
    LastYear,
    read_books,
)
from psx_predictor.companies.events import face_values, load_payouts
from psx_predictor.companies.figures import compared, load_figures
from psx_predictor.companies.group import GroupEarnings, load_group
from psx_predictor.companies.notices import load_notices
from psx_predictor.companies.results import (
    Period,
    Reading,
    financial_quarter,
    period_end,
    read_result,
    year_end_month,
)
from psx_predictor.companies.shariah import Ratio, load_shariah
from psx_predictor.config.loader import load_config
from psx_predictor.processing.known_actions import ACTIONS_FILENAME
from psx_predictor.quant.risk import adjusted_closes
from psx_predictor.research.accounts import (
    Accounts,
    company_accounts,
    load_extra,
    one_time_items,
)
from psx_predictor.research.schemas import OneTimeItem, ResearchReport
from psx_predictor.research.store import ResearchFile, ResearchStore
from psx_predictor.research.valuation import (
    FairValue,
    Range,
    earnings_levels,
    fair_value,
    market_multiples,
    own_multiples,
)
from psx_predictor.storage.parquet_io import read_parquet

YEAR_DAYS = 365
YEAR_SESSIONS, MONTH_SESSIONS = 250, 21
# Below this share of the group's earnings the company's own accounts say little about the
# price: a holding company, for example, shows only the dividends it received.
SMALLEST_OWN_SHARE = 0.2
_WHOSE = {"GROUP": GROUP, "COMPANY": COMPANY}
# A payout in both lists can differ by some days, because Yahoo's ex-dates are not exact.
SAME_PAYOUT_DAYS = 12


@dataclass(frozen=True)
class StockFacts:
    """What is known about one stock today. Earnings are without the one-time items."""

    symbol: str
    name: str
    sector: str
    price: float
    price_day: dt.date
    accounts: str  # "Group" or "Company": whose earnings count
    earned: Optional[LastYear]  # over twelve months, from those accounts
    earned_company: Optional[LastYear]
    earned_group: Optional[LastYear]
    years: list[float]  # full years from the same accounts, oldest first
    company_years: dict[dt.date, float]
    books: Books
    newest: Optional[Reading]  # the newest result against a year before
    newest_period: Optional[Period]
    dividends: float  # rupees per share that went ex in the last twelve months
    book: Optional[float]  # per share, from the newest research file
    book_accounts: Optional[str]
    research_date: Optional[dt.date]
    shariah: list[Ratio] = field(default_factory=list)
    money: Optional[Accounts] = None
    one_time: list[OneTimeItem] = field(default_factory=list)
    momentum: Optional[float] = None  # return over twelve months without the newest one
    own_multiple: Optional[Range] = None
    fair: Optional[FairValue] = None

    @property
    def published(self) -> dict[str, Optional[LastYear]]:
        """Twelve months of earnings as PSX lists them, one-time items included."""
        books = self.books
        return {
            GROUP: books.group.last_year(books.ends),
            COMPANY: books.company.last_year(books.ends),
        }

    @property
    def newest_change(self) -> Optional[tuple[float, Optional[float]]]:
        """Earnings of the newest result and of the year before, without one-time items."""
        if self.newest is None or self.newest_period is None:
            return None
        period, usual = self.newest_period, [self.newest.eps, self.newest.before]
        for item in self.one_time:
            year, quarter = financial_quarter(item.period_end, self.books.year_end)
            back = period.fiscal_year - year
            value = usual[back] if back in (0, 1) else None
            if value is None or not (period.kind == "year" or quarter == period.quarter):
                continue
            if _WHOSE.get(item.accounts or "") in (None, self.newest.accounts):
                usual[back] = value - item.eps_pkr
        return float(usual[0] or 0.0), usual[1]

    @property
    def price_to_earnings(self) -> Optional[float]:
        eps = self.earned.eps if self.earned else None
        return self.price / eps if eps and eps > 0 else None

    @property
    def price_to_book(self) -> Optional[float]:
        return self.price / self.book if self.book and self.book > 0 else None

    @property
    def dividend_yield(self) -> float:
        return self.dividends / self.price

    @property
    def return_on_book(self) -> Optional[float]:
        """Earnings of the same accounts for each rupee of book value."""
        same = {GROUP: self.earned_group, COMPANY: self.earned_company}
        earned = same.get(self.book_accounts or "") or self.earned
        if earned is None or not self.book or self.book <= 0:
            return None
        return earned.eps / self.book

    @property
    def cash_for_profit(self) -> Optional[float]:
        """Cash from the business for each rupee of profit, over the years on file.

        Not for banks: their cash moves with the deposits of their customers.
        """
        if self.money is None or "bank" in self.sector.lower():
            return None
        return self.money.cash_share

    @property
    def debt(self) -> Optional[float]:
        """Interest-bearing debt in percent of the assets, from the PSX list."""
        return next((r.value for r in self.shariah if r.key == "debt"), None)


def today_shares(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """(closes in today's shares, splits with `date` and `ratio`) from a price table.

    Unlike the adjusted close this leaves dividends in, so it fits earnings per share.
    """
    p = prices.sort_values("trade_date")
    days = pd.to_datetime(p["trade_date"]).dt.date
    known = p["split_ratio"] if "split_ratio" in p else pd.Series(1.0, index=p.index)
    ratio = known.astype(float).fillna(1.0).reset_index(drop=True)
    later = ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    closes = pd.Series(p["close"].to_numpy(float) / later.to_numpy(), index=list(days))
    splits = pd.DataFrame({"date": list(days), "ratio": ratio})
    return closes, splits[splits["ratio"] != 1.0].reset_index(drop=True)


def momentum(adjusted: pd.Series) -> Optional[float]:
    """Return with dividends over twelve months, leaving out the newest month.

    The newest month is left out because it often turns round.
    """
    if len(adjusted) <= YEAR_SESSIONS:
        return None
    return float(adjusted.iloc[-1 - MONTH_SESSIONS] / adjusted.iloc[-1 - YEAR_SESSIONS] - 1.0)


def dividends_paid(paths: dict[str, Path], since: dt.date, today: dt.date) -> dict[str, float]:
    """Rupees per share by stock that went ex after `since`, from both payout lists."""
    paid: dict[str, list[tuple[dt.date, float]]] = {}
    file = paths["processed_corporate_actions"] / ACTIONS_FILENAME
    if file.exists():
        actions = read_parquet(file)
        for r in actions[actions["kind"] == "dividend"].itertuples(index=False):
            day = pd.Timestamp(str(r.ex_date)).date()
            paid.setdefault(str(r.symbol), []).append((day, float(r.value)))
    payouts = load_payouts(paths)
    faces = face_values(paths, payouts)
    for r in payouts.itertuples(index=False):
        if pd.isna(r.dividend_pct) or r.symbol not in faces:
            continue
        day = dt.date.fromisoformat(r.ex_date)
        known = paid.setdefault(str(r.symbol), [])
        if all(abs((day - other).days) > SAME_PAYOUT_DAYS for other, _ in known):
            known.append((day, float(r.dividend_pct) * faces[r.symbol] / 100))
    return {
        symbol: round(sum(v for day, v in rows if since < day <= today), 4)
        for symbol, rows in paid.items()
    }


def policy_rate(paths: dict[str, Path]) -> Optional[float]:
    """The newest SBP policy rate in percent."""
    file = paths["processed_macro"] / "macro_daily.parquet"
    if not file.exists():
        return None
    known = read_parquet(file)["sbp_policy_rate"].dropna()
    return float(known.iloc[-1]) if len(known) else None


def research_entries(report: ResearchReport) -> list[Entry]:
    """The earnings per share a research file lists."""
    return [
        Entry(e.period, e.period_end, float(e.eps_pkr))
        for e in report.earnings
        if e.period_end is not None and e.eps_pkr is not None
    ]


def _newest(
    figures: pd.DataFrame, symbol: str, year_end: int, group: GroupEarnings
) -> tuple[Optional[Reading], Optional[Period]]:
    table = compared(figures, symbol)
    table = table[table["eps"].notna()] if len(table) else table
    if table.empty:
        return None, None
    row = next(table.itertuples(index=False))
    kind, year, quarter = str(row.kind), int(row.fiscal_year), int(row.quarter)
    period = Period(kind, year, quarter, period_end(kind, year, quarter, year_end))
    return read_result(row, period, year_end, group), period


def _book_value(report: ResearchReport) -> Optional[float]:
    """Book value per share, worked out from the price-to-book ratio where it is missing."""
    f, close = report.fundamentals, report.price_context.last_close_pkr
    if f.book_value_per_share_pkr is not None:
        return f.book_value_per_share_pkr
    return round(close / f.pb_ratio, 2) if close and f.pb_ratio else None


def _full_years(books: Books, accounts: str) -> list[float]:
    chosen = books.group if accounts == GROUP else books.company
    return [eps for (_, q), eps in sorted(chosen.total.items()) if q == 4]


def load_facts(
    paths: dict[str, Path],
    today: dt.date,
    symbols: Optional[Iterable[str]] = None,
    files: Optional[list[ResearchFile]] = None,
) -> dict[str, StockFacts]:
    """Facts and fair value of every followed stock that has prices and results."""
    config = load_config()
    wanted = (
        list(symbols) if symbols is not None else [s.symbol for s in config.get_enabled_stocks()]
    )
    folder = paths["root"] / "research"
    files = ResearchStore(research_dir=folder).scan() if files is None else files
    reports: dict[str, list[ResearchReport]] = {}
    for f in files:
        if f.is_valid and f.report is not None:
            reports.setdefault(f.symbol, []).append(f.report)
    figures = load_figures(paths)
    if figures.empty:
        return {}
    group, notices = load_group(paths, figures), load_notices(paths)
    paid = dividends_paid(paths, today - dt.timedelta(days=YEAR_DAYS), today)
    screen, extra = load_shariah(), load_extra(folder)

    out: dict[str, StockFacts] = {}
    for symbol in wanted:
        price_file = paths["processed_prices"] / f"{symbol}.parquet"
        own = figures[figures["symbol"] == symbol]
        year_end = year_end_month(notices[notices["symbol"] == symbol]["title"], own, today)
        if not price_file.exists() or own.empty or year_end is None:
            continue
        saved = read_parquet(price_file)
        closes, splits = today_shares(saved)
        closes = closes[closes > 0]
        if closes.empty:
            continue
        newest_first = reports.get(symbol, [])
        books = read_books(
            symbol, figures, group, year_end, map(research_entries, newest_first), splits
        )
        accounts, _ = books.chosen()
        more = extra.get(symbol)
        one_time = one_time_items(newest_first, more, year_end)
        usual = books.without(
            (_WHOSE.get(i.accounts or ""), i.period_end, i.eps_pkr) for i in one_time
        )
        alone, whole = usual.company.last_year(usual.ends), usual.group.last_year(usual.ends)
        yearly = {usual.ends[k]: eps for k, eps in usual.company.total.items() if k[1] == 4}
        reading, period = _newest(figures, symbol, year_end, group)
        stock = config.get_stock(symbol)
        report = newest_first[0] if newest_first else None
        said = _WHOSE.get((report.accounts or "") if report else "")
        out[symbol] = StockFacts(
            symbol=symbol,
            name=stock.name if stock else symbol,
            sector=stock.sector if stock else "",
            price=float(closes.iloc[-1]),
            price_day=closes.index[-1],
            accounts=accounts,
            earned=whole if accounts == GROUP else alone,
            earned_company=alone,
            earned_group=whole,
            years=_full_years(usual, accounts),
            company_years=yearly,
            books=books,
            newest=reading,
            newest_period=period,
            dividends=paid.get(symbol, 0.0),
            book=_book_value(report) if report else None,
            book_accounts=books.research_accounts or said,
            research_date=report.research_date if report else None,
            shariah=screen.ratios.get(symbol, []),
            money=company_accounts(newest_first, more),
            one_time=one_time,
            momentum=momentum(adjusted_closes(saved.assign(symbol=symbol))),
            own_multiple=own_multiples(
                closes, {pd.Timestamp(end): eps for end, eps in yearly.items()}
            ),
        )
    return _with_fair_values(out, policy_rate(paths))


def _own_accounts_count(f: StockFacts) -> bool:
    alone, whole = f.earned_company, f.earned_group
    if alone is None or whole is None or whole.eps <= 0:
        return alone is not None
    return alone.eps >= SMALLEST_OWN_SHARE * whole.eps


def _with_fair_values(facts: dict[str, StockFacts], rate: Optional[float]) -> dict[str, StockFacts]:
    market = market_multiples(f.price_to_earnings for f in facts.values())
    out = {}
    for symbol, f in facts.items():
        alone = f.earned_company
        full = [f.company_years[end] for end in sorted(f.company_years)]
        capital_eps: Optional[Range] = None
        same = {GROUP: f.earned_group, COMPANY: f.earned_company}.get(f.book_accounts or "")
        if same is not None:
            years = full if f.book_accounts == COMPANY else f.years if f.accounts == GROUP else []
            capital_eps = earnings_levels(same.eps, years)
        value = fair_value(
            f.earned.eps if f.earned else None,
            f.years,
            f.own_multiple if _own_accounts_count(f) else None,
            earnings_levels(alone.eps, full) if alone else None,
            market,
            f.book,
            capital_eps,
            rate,
        )
        out[symbol] = replace(f, fair=value)
    return out


def official_numbers(facts: Iterable[StockFacts]) -> str:
    """The PSX numbers of some stocks as text for the research prompt."""
    lines = []
    for f in facts:
        lines.append(f"### {f.symbol}")
        for name, earned in (
            ("group", f.published[GROUP]),
            ("company alone", f.published[COMPANY]),
        ):
            if earned is not None:
                lines.append(
                    f"- Earnings per share, {name}: Rs {earned.eps:g} "
                    f"({earned.kind} to {earned.end})"
                )
        if f.newest is not None and f.newest_period is not None:
            lines.append(
                f"- Newest result: period to {f.newest_period.end}, Rs {f.newest.eps:g} per "
                f"share ({f.newest.accounts.lower()})"
            )
        for item in f.one_time:
            whose = f" ({item.accounts.lower()} accounts)" if item.accounts else ""
            lines.append(
                f"- One-time item known so far, quarter to {item.period_end}: "
                f"Rs {item.eps_pkr:+g} per share{whose}. {item.what}".rstrip()
            )
        lines.append(f"- Dividends that went ex in the last 12 months: Rs {f.dividends:g}")
        ratios = ", ".join(f"{r.name.lower()} {r.value:g}%" for r in f.shariah)
        if ratios:
            lines.append(f"- Shariah screening of PSX: {ratios}")
        lines.append("")
    return "\n".join(lines).strip()
