"""How the ratings did against the KSE-100 after one, three and six months.

A rating counts from the first close after its day, because nobody could have bought before.
Both sides include dividends: adjusted closes for the stock, and the KSE-100, which PSX
calculates as a total return index.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

import pandas as pd

from psx_predictor.quant.risk import adjusted_closes
from psx_predictor.research.ranking import load_ratings
from psx_predictor.research.store import ResearchFile
from psx_predictor.storage.parquet_io import read_parquet

MONTHS = (1, 3, 6)
RESEARCH, OWN = "Research files", "Our ranking"
# The same rating of the same source again within this time is no new call.
REPEAT_DAYS = 28
# Fewer finished calls than this can turn out either way by luck.
ENOUGH = 30


class Call(NamedTuple):
    """One rating on one day."""

    source: str
    symbol: str
    day: dt.date
    rating: str  # BUY, HOLD or SELL


def research_calls(files: Iterable[ResearchFile]) -> list[Call]:
    """The ratings of the valid research files; STRONG_BUY counts as BUY."""
    out = []
    for f in files:
        if not f.is_valid or f.report is None or not f.report.recommendation.stance:
            continue
        rating = f.report.recommendation.stance.replace("STRONG_", "")
        out.append(Call(RESEARCH, f.symbol, f.report.research_date, rating))
    return out


def ranking_calls(saved: pd.DataFrame) -> list[Call]:
    """The first saved ranking of every month."""
    if saved.empty:
        return []
    first = saved.groupby(saved["date"].str[:7])["date"].transform("min")
    return [
        Call(OWN, str(r.symbol), dt.date.fromisoformat(str(r.date)), str(r.rating))
        for r in saved[saved["date"] == first].itertuples(index=False)
    ]


def without_repeats(calls: Iterable[Call]) -> list[Call]:
    """Leave out a rating that only repeats the one before it."""
    kept: dict[tuple[str, str], Call] = {}
    out = []
    for call in sorted(calls, key=lambda c: c.day):
        last = kept.get((call.source, call.symbol))
        again = last is not None and last.rating == call.rating
        if again and last is not None and (call.day - last.day).days < REPEAT_DAYS:
            continue
        kept[call.source, call.symbol] = call
        out.append(call)
    return out


def _gain(closes: pd.Series, start: dt.date, end: dt.date) -> Optional[float]:
    part = closes[(closes.index >= start) & (closes.index <= end)]
    return float(part.iloc[-1] / part.iloc[0] - 1.0) if len(part) > 1 else None


def outcomes(calls: Iterable[Call], closes: dict[str, pd.Series], index: pd.Series) -> pd.DataFrame:
    """Each call with its return minus the KSE-100's: after 1, 3, 6 months and until now.

    `closes` and `index` are daily values by date, oldest first. A month that is not over yet
    stays empty.
    """
    rows = []
    for call in calls:
        own = closes.get(call.symbol)
        if own is None or own.empty or index.empty:
            continue
        shared = sorted(set(own.index) & set(index.index))
        after = [d for d in shared if d > call.day]
        row: dict[str, object] = {**call._asdict(), "start": after[0] if after else None}
        newest = shared[-1] if shared else None
        for months in MONTHS:
            ahead = None
            if after and newest is not None:
                end = (pd.Timestamp(after[0]) + pd.DateOffset(months=months)).date()
                if newest >= end:
                    ahead = _ahead(own, index, after[0], end)
            row[f"ahead_{months}m"] = ahead
        now = _ahead(own, index, after[0], newest) if after and newest is not None else None
        row["ahead_now"] = now
        rows.append(row)
    columns = [*Call._fields, "start", *(f"ahead_{m}m" for m in MONTHS), "ahead_now"]
    table = pd.DataFrame(rows, columns=columns)
    numbers = [c for c in columns if c.startswith("ahead")]
    return table.astype(dict.fromkeys(numbers, float))


def _ahead(own: pd.Series, index: pd.Series, start: dt.date, end: dt.date) -> Optional[float]:
    stock, market = _gain(own, start, end), _gain(index, start, end)
    return stock - market if stock is not None and market is not None else None


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """By source and rating: how many calls are over, their average lead, and how many led."""
    rows = []
    for source in (RESEARCH, OWN):
        for rating in ("BUY", "HOLD", "SELL"):
            part = table[(table["source"] == source) & (table["rating"] == rating)]
            if part.empty:
                continue
            row: dict[str, object] = {"source": source, "rating": rating, "calls": len(part)}
            for name in (*(f"{m}m" for m in MONTHS), "now"):
                known = part[f"ahead_{name}"].dropna()
                row[f"count_{name}"] = len(known)
                row[f"mean_{name}"] = known.mean() if len(known) else None
                row[f"led_{name}"] = float((known > 0).mean()) if len(known) else None
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame, source: str, months: int = 1) -> str:
    """One plain sentence on whether the BUY ratings of a source did better than the rest."""
    known = table[table["source"] == source].dropna(subset=[f"ahead_{months}m"])
    done = known[f"ahead_{months}m"]
    bought = known["rating"] == "BUY"
    span = "one month" if months == 1 else f"{months} months"
    if len(known) == 0:
        return f"No rating is {span} old yet."
    if len(known) < ENOUGH or bought.sum() < 5 or (~bought).sum() < 5:
        return f"Only {len(known)} ratings are {span} old. That is too few to judge."
    lead = done[bought].mean() - done[~bought].mean()
    word = "better" if lead > 0 else "worse"
    return (
        f"After {span}, stocks with a BUY did {abs(lead) * 100:.1f} points {word} than the "
        f"others ({int(bought.sum())} against {int((~bought).sum())} ratings)."
    )


def load_track(paths: dict[str, Path], files: Iterable[ResearchFile]) -> pd.DataFrame:
    """The outcomes of all research ratings and of our own ranking so far."""
    calls = without_repeats(research_calls(files))
    calls += ranking_calls(load_ratings(paths))
    macro = paths["processed_macro"] / "macro_daily.parquet"
    if not macro.exists():
        return outcomes([], {}, pd.Series(dtype=float))
    known = read_parquet(macro).dropna(subset=["kse100_index"]).sort_values("session_date")
    days = pd.to_datetime(known["session_date"]).dt.date
    index = pd.Series(known["kse100_index"].to_numpy(float), index=list(days))
    closes = {}
    for symbol in {c.symbol for c in calls}:
        file = paths["processed_prices"] / f"{symbol}.parquet"
        if file.exists():
            closes[symbol] = adjusted_closes(read_parquet(file).assign(symbol=symbol))
    return outcomes(calls, closes, index)
