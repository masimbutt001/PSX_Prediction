"""Insider filings and share buy-backs from PSX company announcements.

Directors, the CEO, executives and substantial shareholders must tell PSX when they deal
in their company's shares. PSX titles these "Disclosure of Interest by a Director, CEO,
or Executive ... and the Substantial Shareholders". The filing itself is usually a
scanned form, so the app knows *that* an insider dealt on a date, not yet which way or
how much. Buy-backs are the company buying its own shares.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

INSIDER_RE = re.compile(r"disclosure of interest|u/c\s*5\.6\.1|substantial shareholder", re.I)
BUYBACK_RE = re.compile(r"buy[\s-]*back|purchase of (its )?(own )?shares|section 88", re.I)
COLUMNS = ["symbol", "date", "kind", "title", "document_url"]


def classify(title: str) -> Optional[str]:
    """'Insider filing', 'Buy-back' or None for an announcement title."""
    if not isinstance(title, str):
        return None
    if INSIDER_RE.search(title):
        return "Insider filing"
    if BUYBACK_RE.search(title):
        return "Buy-back"
    return None


def insider_events(announcements: pd.DataFrame, symbol: Optional[str] = None) -> pd.DataFrame:
    """Insider filings and buy-back notices, newest first."""
    if announcements is None or announcements.empty or "title" not in announcements.columns:
        return pd.DataFrame(columns=COLUMNS)
    df = announcements
    if symbol:
        df = df[df["symbol"].astype(str).str.upper() == symbol.upper()]
    kinds = df["title"].map(classify)
    df = df[kinds.notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df["kind"] = kinds[kinds.notna()]
    df["date"] = pd.to_datetime(df["announcement_date"], errors="coerce").dt.date
    if "document_url" not in df.columns:
        df["document_url"] = None
    out = df.dropna(subset=["date"])[COLUMNS]
    out = out.drop_duplicates(["symbol", "date", "title"])
    return out.sort_values("date", ascending=False).reset_index(drop=True)


def load_announcements(paths: dict[str, Path]) -> pd.DataFrame:
    from psx_predictor.quant.data import read_or_empty

    return read_or_empty(paths["raw_announcements"] / "announcements.parquet")


def summary(
    events: pd.DataFrame, today: Optional[pd.Timestamp] = None, days: int = 90
) -> pd.DataFrame:
    """Per stock: filings and buy-back notices in the last `days` days, and the latest."""
    if events.empty:
        return pd.DataFrame(columns=["symbol", "insider_filings", "buyback_notices", "latest"])
    ref = (today or pd.Timestamp.today()).date()
    cut = ref - pd.Timedelta(days=days)
    recent = events[events["date"] >= cut]
    rows = []
    for sym, g in events.groupby("symbol"):
        r = recent[recent["symbol"] == sym]
        rows.append(
            {
                "symbol": sym,
                "insider_filings": int((r["kind"] == "Insider filing").sum()),
                "buyback_notices": int((r["kind"] == "Buy-back").sum()),
                "latest": g["date"].max(),
            }
        )
    return pd.DataFrame(rows).sort_values("latest", ascending=False).reset_index(drop=True)
