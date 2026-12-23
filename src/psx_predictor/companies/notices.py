"""The saved PSX notices in the shape the results and calendar code needs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from psx_predictor.storage.parquet_io import read_parquet

COLUMNS = ["id", "symbol", "title", "day", "is_result"]


def load_notices(paths: dict[str, Path]) -> pd.DataFrame:
    """Every saved notice with its day, and whether it announces results."""
    # Imported here because the news package itself uses this module.
    from psx_predictor.news.classifier import EventCategory, EventClassifier

    file = paths["raw_announcements"] / "announcements.parquet"
    if not file.exists():
        return pd.DataFrame(columns=COLUMNS)
    raw = read_parquet(file)
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    day = pd.to_datetime(raw["announcement_date"], errors="coerce")
    raw = raw.assign(day=day.dt.date, title=raw["title"].fillna("").astype(str))[day.notna()]
    read = EventClassifier().classify_notice
    results = [read(title)[0] == EventCategory.EARNINGS.value for title in raw["title"]]
    out = raw.assign(is_result=results).rename(columns={"announcement_id": "id"})
    return out[COLUMNS].reset_index(drop=True)
