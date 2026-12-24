"""One rating rule for all followed stocks, so that they are compared with each other.

Four groups count the same: value, quality, growth and momentum. In each group a stock gets
its place among the followed stocks (0 is the weakest, 100 the best), and the average of the
four groups gives the rank. The weights were set before looking at results and are not tuned.
A test of a simpler version (earnings yield, yearly growth, momentum) on 2023 to 2026 showed
no advantage for the best stocks, so this is an order by facts and not a forecast. `track.py`
follows how the ratings do from now on.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from psx_predictor.research.facts import StockFacts
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

GROUPS = ("value", "quality", "growth", "momentum")
FEWEST_GROUPS = 3
FEWEST_STOCKS = 10
# The best and the weakest stocks that can get a BUY or a SELL: 8 of 30.
EDGE_SHARE = 8 / 30
BUY, HOLD, SELL = "BUY", "HOLD", "SELL"

SAVED = [
    "date",
    "symbol",
    "rank",
    "rating",
    "score",
    *GROUPS,
    "price",
    "low",
    "middle",
    "high",
    "weak",
    "accounts",
]


def _change(now: Optional[float], before: Optional[float]) -> Optional[float]:
    if now is None or before is None or before == 0:
        return None
    return (now - before) / abs(before)


def measures(f: StockFacts) -> dict[str, dict[str, Optional[float]]]:
    """The numbers behind each group; more is better in all of them."""
    earned = f.earned.eps if f.earned else None
    money = f.money
    return {
        "value": {
            "earnings yield": earned / f.price if earned is not None else None,
            "book yield": f.book / f.price if f.book is not None else None,
            "dividend yield": f.dividend_yield,
        },
        "quality": {
            "return on book value": f.return_on_book,
            "little debt": -f.debt if f.debt is not None else None,
            "cash for profit": money.cash_share if money else None,
        },
        "growth": {
            "newest result": _change(f.newest.eps, f.newest.before) if f.newest else None,
            "last full year": _change(*f.years[:-3:-1]) if len(f.years) > 1 else None,
        },
        "momentum": {"twelve months": f.momentum},
    }


def _priced(f: StockFacts) -> str:
    """Whether the price is 'low' or 'high' against the fair value, or '' when unclear.

    The middle decides, except where the earnings swing so much that the fair value says
    little: there the price must be outside the whole range.
    """
    if f.fair is None:
        return ""
    low, middle, high = f.fair.value
    if f.fair.is_weak:
        return "low" if f.price < low else "high" if f.price > high else ""
    return "low" if f.price < middle else "high"


def rate(facts: Iterable[StockFacts]) -> pd.DataFrame:
    """Rank, group scores and rating of every stock with enough numbers, best first."""
    stocks = {f.symbol: f for f in facts}
    rows = {
        s: {
            (group, name): value
            for group, part in measures(f).items()
            for name, value in part.items()
        }
        for s, f in stocks.items()
    }
    raw = pd.DataFrame.from_dict(rows, orient="index").astype(float)
    if len(raw) < FEWEST_STOCKS:
        return pd.DataFrame(columns=SAVED)
    # Places from 0 to 100; stocks with the same number share the middle place.
    count = raw.count()
    places = (raw.rank() - 1) / (count - 1).where(count > 1) * 100
    table = pd.DataFrame(
        {g: places[[c for c in places.columns if c[0] == g]].mean(axis=1) for g in GROUPS}
    )
    table = table[table.count(axis=1) >= FEWEST_GROUPS]
    table["score"] = table[list(GROUPS)].mean(axis=1)
    table = table.sort_values(["score", "value"], ascending=False).round(1)
    table["rank"] = range(1, len(table) + 1)

    edge = round(len(table) * EDGE_SHARE)
    ratings = []
    for symbol, rank in table["rank"].items():
        f = stocks[str(symbol)]
        loses = f.earned is not None and f.earned.eps <= 0
        if rank <= edge and not loses and _priced(f) == "low":
            ratings.append(BUY)
        elif rank > len(table) - edge and (loses or _priced(f) == "high"):
            ratings.append(SELL)
        else:
            ratings.append(HOLD)
    table["rating"] = ratings
    table["price"] = [stocks[str(s)].price for s in table.index]
    table["accounts"] = [stocks[str(s)].accounts for s in table.index]
    for level in ("low", "middle", "high"):
        table[level] = [
            round(getattr(f.fair.value, level), 2) if (f := stocks[str(s)]).fair else None
            for s in table.index
        ]
    table["weak"] = [bool((f := stocks[str(s)]).fair and f.fair.is_weak) for s in table.index]
    day = max(f.price_day for f in stocks.values())
    table = table.reset_index(names="symbol").assign(date=day.isoformat())
    return table[SAVED]


def ratings_file(paths: dict[str, Path]) -> Path:
    return paths["processed_companies"] / "ratings.parquet"


def load_ratings(paths: dict[str, Path]) -> pd.DataFrame:
    """Every saved ranking, one per trading day."""
    file = ratings_file(paths)
    return read_parquet(file) if file.exists() else pd.DataFrame(columns=SAVED)


def save_ratings(paths: dict[str, Path], table: pd.DataFrame) -> bool:
    """Add today's ranking. A day that is saved already stays as it was.

    Ratings are only worth following if nobody can change them afterwards.
    """
    if table.empty:
        return False
    old = load_ratings(paths)
    if str(table["date"].iloc[0]) in set(old["date"]):
        return False
    new = pd.concat([old, table], ignore_index=True) if len(old) else table
    write_parquet_atomic(new, ratings_file(paths))
    return True


def changes_since(saved: pd.DataFrame, day: Optional[dt.date] = None) -> pd.DataFrame:
    """Stocks whose rating in the newest saved ranking differs from the one before it."""
    days = sorted(set(saved["date"]))
    if day is not None:
        days = [d for d in days if d <= day.isoformat()]
    if len(days) < 2:
        return pd.DataFrame(columns=["symbol", "before", "now"])
    before, now = (saved[saved["date"] == d].set_index("symbol")["rating"] for d in days[-2:])
    both = pd.DataFrame({"before": before, "now": now}).dropna()
    return both[both["before"] != both["now"]].reset_index(names="symbol")
