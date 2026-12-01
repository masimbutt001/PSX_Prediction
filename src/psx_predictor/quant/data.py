"""Load adjusted closes, news and macro for the quant studies."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from psx_predictor.quant.risk import adjusted_closes
from psx_predictor.storage.parquet_io import read_parquet

# Sector name in config/stocks.yaml for the oil and gas explorers.
EXPLORATION_SECTOR = "Oil & Gas Exploration"


def read_or_empty(path: Path) -> pd.DataFrame:
    """A parquet file, or an empty frame when it is missing or unreadable."""
    try:
        return read_parquet(path) if path.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def load_closes(paths: dict[str, Path], symbols: Iterable[str]) -> dict[str, pd.Series]:
    """Adjusted closes per symbol (stocks without processed prices are left out)."""
    out: dict[str, pd.Series] = {}
    for sym in symbols:
        df = read_or_empty(paths["processed_prices"] / f"{sym}.parquet")
        if df.empty:
            continue
        c = adjusted_closes(df)
        if not c.empty:
            out[sym] = c.rename(sym)
    return out


def load_news(paths: dict[str, Path]) -> pd.DataFrame:
    return read_or_empty(paths["processed_news"] / "news_signals.parquet")


def load_macro(paths: dict[str, Path]) -> pd.DataFrame:
    return read_or_empty(paths["processed_macro"] / "macro_daily.parquet")


def raw_macro_file(paths: dict[str, Path]) -> Path:
    return paths["raw_macro"] / "macro_raw.parquet"
