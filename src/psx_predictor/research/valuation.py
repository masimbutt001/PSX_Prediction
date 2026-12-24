"""A fair value for each stock as low, middle and high, calculated the same way for all.

Three simple ways, and the average of those that can be used:

1. "Its own usual price": what the market paid for one rupee of its yearly earnings on a
   normal day of the last two years.
2. "The other stocks": what the followed stocks cost today for one rupee of earnings.
3. "Its own capital": what its book value is worth when it earns more or less than
   investors ask for (the SBP policy rate plus a premium for the risk of shares).

Earnings swing, so each way uses three levels: the last twelve months, the average of the
last three financial years, and the middle of the two. Broker targets are not used.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Iterable, NamedTuple, Optional

import pandas as pd

# Return asked for shares above the policy rate, and yearly growth in the very long run
# (about inflation of 5 to 7 percent plus some real growth). Percent a year.
RISK_PREMIUM = 6.0
LONG_GROWTH = 8.0
# Returns on book value outside this range do not last.
LOWEST_ROE, HIGHEST_ROE = 0.05, 0.35
# Prices above this many years of earnings say that the earnings were unusual.
HIGHEST_PE = 40.0
OWN_DAYS = 500
FEWEST_OWN_DAYS = 200
YEARS = 3
# High minus low above this many times the middle: the earnings swing too much to say.
WIDE = 1.25
# Companies publish yearly results within about four months after the year has ended.
RESULT_DELAY = pd.DateOffset(months=4)

OWN, OTHERS, CAPITAL = "Its own usual price", "The other stocks", "Its own capital"


class Range(NamedTuple):
    low: float
    middle: float
    high: float


@dataclass(frozen=True)
class FairValue:
    """Rupees per share, and how each way got there."""

    value: Range
    ways: dict[str, Range]
    earnings: Range  # earnings per share that were used
    notes: list[str] = field(default_factory=list)

    @property
    def spread(self) -> float:
        """High above low, as a share of the middle."""
        return (self.value.high - self.value.low) / self.value.middle

    @property
    def is_weak(self) -> bool:
        """The earnings swing so much, or were losses, that the value says little."""
        return self.spread > WIDE or self.earnings.low <= 0

    def against(self, price: float) -> float:
        """How far the middle value is above (+) or below (-) the price."""
        return self.value.middle / price - 1.0

    def verdict(self, price: float) -> str:
        """Where the price stands: 'below', 'inside' or 'above' the range."""
        if price < self.value.low:
            return "below"
        return "above" if price > self.value.high else "inside"


def earnings_levels(last_year: float, years: Iterable[float]) -> Range:
    """Low, middle and high from the last twelve months and the last full years."""
    full = list(years)[-YEARS:]
    usual = statistics.fmean(full) if full else last_year
    low, high = sorted((last_year, usual))
    return Range(low, (low + high) / 2, high)


def own_multiples(
    closes: pd.Series, yearly: dict[pd.Timestamp, float], days: int = OWN_DAYS
) -> Optional[Range]:
    """Usual price for one rupee of earnings, from daily closes in today's shares.

    `yearly` holds the earnings per share by the last day of each financial year. A day only
    knows the years whose results were out by then.
    """
    if closes.empty or not yearly:
        return None
    dates = pd.to_datetime(pd.Index(closes.index))
    prices = pd.Series(closes.to_numpy(float), index=dates).sort_index().iloc[-days:]
    known = pd.Series({end + RESULT_DELAY: eps for end, eps in yearly.items()}).sort_index()
    eps = known.reindex(known.index.union(prices.index)).ffill().reindex(prices.index)
    ratio = (prices / eps.where(eps > 0)).dropna()
    ratio = ratio[ratio <= HIGHEST_PE]
    if len(ratio) < FEWEST_OWN_DAYS:
        return None
    return Range(*(float(ratio.quantile(q)) for q in (0.25, 0.5, 0.75)))


def market_multiples(ratios: Iterable[Optional[float]]) -> Optional[Range]:
    """What the followed stocks cost now for one rupee of earnings."""
    known = pd.Series([r for r in ratios if r is not None and 0 < r <= HIGHEST_PE], dtype=float)
    if len(known) < 10:
        return None
    return Range(*(float(known.quantile(q)) for q in (0.25, 0.5, 0.75)))


def capital_value(book: float, eps: Range, policy_rate: float) -> Range:
    """Book value times what each rupee of it is worth at the return it earns."""
    out = []
    # The low value asks for two points more a year, the high value for two points less.
    for earned, extra in zip(eps, (2.0, 0.0, -2.0), strict=True):
        roe = min(max(earned / book, LOWEST_ROE), HIGHEST_ROE)
        asked = max(policy_rate + RISK_PREMIUM + extra, LONG_GROWTH + 4.0) / 100
        growth = min(LONG_GROWTH / 100, roe * 0.6)
        out.append(book * (roe - growth) / (asked - growth))
    return Range(*sorted(out))


def fair_value(
    last_year: Optional[float],
    years: Iterable[float],
    own: Optional[Range],
    own_earnings: Optional[Range],
    market: Optional[Range],
    book: Optional[float],
    book_earnings: Optional[Range],
    policy_rate: Optional[float],
) -> Optional[FairValue]:
    """The average of the ways that can be used; None with fewer than two.

    `own` was measured on the company's own accounts, so it is applied to `own_earnings`
    from the same accounts, and `book` goes with `book_earnings` for the same reason. "The
    other stocks" uses the accounts that count (`last_year`, `years`).
    """
    if last_year is None:
        return None
    eps = earnings_levels(last_year, years)
    notes = []
    if eps.low <= 0:
        notes.append("It lost money in some of these years.")
    ways: dict[str, Range] = {}

    def times(ratio: Range, earned: Range) -> Optional[Range]:
        if earned.middle <= 0:
            return None
        low = max(earned.low, earned.middle / 2)
        return Range(ratio.low * low, ratio.middle * earned.middle, ratio.high * earned.high)

    for name, ratio, earned in ((OWN, own, own_earnings), (OTHERS, market, eps)):
        value = times(ratio, earned) if ratio is not None and earned is not None else None
        if value is not None:
            ways[name] = value
    if book is not None and book > 0 and policy_rate is not None:
        ways[CAPITAL] = capital_value(book, book_earnings or eps, policy_rate)
    if len(ways) < 2:
        return None
    value = Range(*(statistics.fmean(w[i] for w in ways.values()) for i in range(3)))
    fair = FairValue(value, ways, eps, notes)
    if fair.spread > WIDE:
        notes.append("Its earnings swing a lot from year to year.")
    return fair
