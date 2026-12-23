"""Sales, profit and earnings per share from the PSX company pages.

The daily run already reads each company's page for its notices. The same page has a table
with the last four years and the last four quarters, so these figures cost no extra request.
The quarters always include the same quarter of the year before, which is the fair one to
compare with.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from bs4 import BeautifulSoup, Tag

from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

COLUMNS = [
    "symbol",
    "kind",  # "year" or "quarter"
    "fiscal_year",
    "quarter",  # 1 to 4; 4 for a full year
    "sales",  # thousand rupees; total income for banks
    "profit",  # after tax, thousand rupees
    "eps",  # rupees per share
    "first_seen",  # the day this program first saw the figures (Karachi time)
]
KEY = ["symbol", "kind", "fiscal_year", "quarter"]

_SALES_ROWS = ("sales", "total income", "revenue", "mark-up earned")


def figures_file(paths: dict[str, Path]) -> Path:
    """Where the figures of all companies are saved."""
    return paths["processed_companies"] / "figures.parquet"


def number(text: str) -> Optional[float]:
    """'1,234.5' as 1234.5 and '(12)' as -12; None when the cell holds no number."""
    cleaned = text.replace(",", "").strip()
    match = re.fullmatch(r"(\()?\s*(-?\d+(?:\.\d+)?)\s*\)?", cleaned)
    if match is None:
        return None
    value = float(match.group(2))
    return -abs(value) if match.group(1) else value


def _period(label: str) -> Optional[tuple[str, int, int]]:
    """'2026' as a year and 'Q1 2027' as a quarter of the company's financial year."""
    text = label.strip()
    if re.fullmatch(r"20\d\d", text):
        return ("year", int(text), 4)
    match = re.fullmatch(r"Q([1-4])\s+(20\d\d)", text, re.IGNORECASE)
    return ("quarter", int(match.group(2)), int(match.group(1))) if match else None


def parse_figures(html: str, symbol: str) -> pd.DataFrame:
    """The yearly and quarterly figures on a PSX company page, one row per period."""
    section = BeautifulSoup(html, "html.parser").find(id="financials")
    rows: list[dict[str, Any]] = []
    if not isinstance(section, Tag):
        return pd.DataFrame(columns=COLUMNS[:-1])
    for table in section.find_all("table"):
        periods = [_period(th.get_text(" ", strip=True)) for th in table.find_all("th")[1:]]
        cells: dict[str, list[Optional[float]]] = {}
        for tr in table.find_all("tr"):
            texts = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(texts) > 1:
                cells[texts[0].lower()] = [number(t) for t in texts[1:]]
        # Holding companies have a "Sales" row without numbers and fill "Total Income".
        filled = (cells[name] for name in _SALES_ROWS if name in cells)
        sales = next((row for row in filled if any(v is not None for v in row)), [])
        profit = next((v for k, v in cells.items() if k.startswith("profit after tax")), [])
        eps = cells.get("eps", [])
        for i, period in enumerate(periods):
            if period is None:
                continue
            values = [column[i] if i < len(column) else None for column in (sales, profit, eps)]
            if values[1] is None and values[2] is None:
                continue
            rows.append(
                {
                    "symbol": symbol.strip().upper(),
                    "kind": period[0],
                    "fiscal_year": period[1],
                    "quarter": period[2],
                    "sales": values[0],
                    "profit": values[1],
                    "eps": values[2],
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS[:-1])


def load_figures(paths: dict[str, Path]) -> pd.DataFrame:
    """All saved figures; an empty table before the first run."""
    file = figures_file(paths)
    return read_parquet(file) if file.exists() else pd.DataFrame(columns=COLUMNS)


def save_figures(paths: dict[str, Path], fresh: pd.DataFrame, today: dt.date) -> int:
    """Add new periods and corrected numbers; returns how many periods are new.

    A period keeps the day it was first seen, also when its numbers are corrected later.
    """
    if fresh.empty:
        return 0
    old = load_figures(paths)
    seen = {tuple(row[KEY]): row["first_seen"] for _, row in old.iterrows()}
    fresh = fresh.drop_duplicates(subset=KEY, keep="last").copy()
    keys = [tuple(row) for row in fresh[KEY].itertuples(index=False)]
    fresh["first_seen"] = [seen.get(key, today.isoformat()) for key in keys]
    combined = fresh if old.empty else pd.concat([old, fresh], ignore_index=True)
    combined = combined.drop_duplicates(subset=KEY, keep="last").sort_values(KEY)
    write_parquet_atomic(combined[COLUMNS].reset_index(drop=True), figures_file(paths))
    return sum(key not in seen for key in keys)


def change(now: Optional[float], before: Optional[float]) -> Optional[float]:
    """Growth from `before` to `now`; None when the base is zero or a loss."""
    if now is None or before is None or pd.isna(now) or pd.isna(before) or before <= 0:
        return None
    return float(now / before - 1.0)


def compared(figures: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Periods of one company, newest first, each beside the same period a year earlier.

    Adds `sales_before`, `profit_before`, `eps_before` and the three `_change` columns.
    """
    own = figures[figures["symbol"] == symbol]
    if own.empty:
        return own
    before = own.assign(fiscal_year=own["fiscal_year"] + 1).drop(columns=["first_seen"])
    out = own.merge(before, on=KEY, how="left", suffixes=("", "_before"))
    for name in ("sales", "profit", "eps"):
        pairs = zip(out[name], out[f"{name}_before"], strict=True)
        out[f"{name}_change"] = [change(now, old) for now, old in pairs]
    # A full year is newer than its own quarters and older than the next year's first one.
    out["order"] = out["fiscal_year"] * 10 + out["quarter"] + (out["kind"] == "year") * 0.5
    return out.sort_values("order", ascending=False).drop(columns=["order"]).reset_index(drop=True)
