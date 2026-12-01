"""Recorded corporate actions (splits, bonus issues, cash dividends) for each stock.

The price sources give raw traded prices with no corporate actions, and the PSX Data
Portal only lists payouts from mid-2025 on. Yahoo Finance keeps the full split, bonus
and dividend history for most PSX stocks, so it is fetched once in a while
(`psx data corporate-actions`) and saved locally to
``data/processed/corporate_actions/actions.parquet``. ``config/corporate_actions.yaml``
adds or corrects events by hand (for stocks Yahoo does not cover).

Table columns:
    symbol   PSX ticker
    ex_date  first session the stock trades without the entitlement (Yahoo's date,
             which can be a few sessions off; splits are pinned to the real price gap)
    kind     "split" (bonus issues are splits too: a 10% bonus is ratio 1.1) or "dividend"
    value    split: shares after / shares before; dividend: PKR per share
    basis    dividends only: "current" = per share as the stock trades today (Yahoo
             divides old dividends by later splits), "raw" = per share on the day paid
    source   where the row came from
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
import yaml
from loguru import logger

ACTIONS_FILENAME = "actions.parquet"
MANUAL_FILENAME = "corporate_actions.yaml"
COLUMNS = ["symbol", "ex_date", "kind", "value", "basis", "source"]


def empty_actions() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def _actions_file(data_dir: Optional[Path] = None) -> Optional[Path]:
    try:
        if data_dir is None:
            from psx_predictor.config.loader import load_config

            data_dir = Path(load_config().settings.data_dir)
        return Path(data_dir) / "processed" / "corporate_actions" / ACTIONS_FILENAME
    except Exception:
        return None


def _manual_file() -> Optional[Path]:
    try:
        from psx_predictor.config.loader import find_default_config_dir

        return find_default_config_dir() / MANUAL_FILENAME
    except Exception:
        return None


def _parse_ratio(raw: Any) -> float:
    """'5:1', '110:100', 1.1 or '10%' (bonus) -> shares after / shares before."""
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if text.endswith("%"):
        return 1.0 + float(text[:-1]) / 100.0
    if ":" in text:
        after, before = text.split(":", 1)
        return float(after) / float(before)
    return float(text)


def parse_manual_actions(data: Any) -> pd.DataFrame:
    """Rows from corporate_actions.yaml: a list under `actions:` (see that file)."""
    items = (data or {}).get("actions") if isinstance(data, dict) else data
    rows: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        try:
            sym = str(item["symbol"]).strip().upper()
            day = pd.Timestamp(item["ex_date"]).date()
        except (KeyError, ValueError, TypeError):
            logger.warning(f"Skipping corporate action without symbol/ex_date: {item}")
            continue
        ratio: Optional[float] = None
        if item.get("split") is not None:
            ratio = _parse_ratio(item["split"])
        elif item.get("bonus") is not None:
            ratio = 1.0 + float(str(item["bonus"]).rstrip("%")) / 100.0
        if ratio is not None:
            rows.append(
                {
                    "symbol": sym,
                    "ex_date": day,
                    "kind": "split",
                    "value": ratio,
                    "basis": "",
                    "source": "manual",
                }
            )
        if item.get("dividend") is not None:
            rows.append(
                {
                    "symbol": sym,
                    "ex_date": day,
                    "kind": "dividend",
                    "value": float(item["dividend"]),
                    "basis": "raw",
                    "source": "manual",
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS) if rows else empty_actions()


@lru_cache(maxsize=8)
def _read_cached(path_str: str, mtime: float) -> pd.DataFrame:
    path = Path(path_str)
    if path.suffix == ".parquet":
        from psx_predictor.storage.parquet_io import read_parquet

        df = read_parquet(path)
    else:
        with open(path, "r", encoding="utf-8") as f:
            df = parse_manual_actions(yaml.safe_load(f))
    if df.empty:
        return empty_actions()
    df = df.copy()
    df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.date
    df["symbol"] = df["symbol"].astype(str).str.upper()
    if "basis" not in df.columns:
        df["basis"] = ""
    return df[COLUMNS]


def _read(path: Optional[Path]) -> pd.DataFrame:
    if path is None or not path.exists():
        return empty_actions()
    try:
        return _read_cached(str(path), path.stat().st_mtime)
    except Exception as exc:
        logger.warning(f"Could not read corporate actions from {path}: {exc}")
        return empty_actions()


def load_known_actions(
    symbol: str, data_dir: Optional[Path] = None, manual_file: Optional[Path] = None
) -> pd.DataFrame:
    """Recorded actions for one stock. Manual entries replace fetched ones of the same
    kind within 10 days. Returns an empty table when nothing is saved."""
    sym = symbol.strip().upper()
    fetched = _read(_actions_file(data_dir))
    manual = _read(manual_file if manual_file is not None else _manual_file())
    fetched = fetched[fetched["symbol"] == sym]
    manual = manual[manual["symbol"] == sym]
    if fetched.empty:
        out = manual
    elif manual.empty:
        out = fetched
    else:
        keep = []
        for _, row in fetched.iterrows():
            near = [
                k == row["kind"] and abs((d - row["ex_date"]).days) <= 10
                for k, d in zip(manual["kind"], manual["ex_date"], strict=True)
            ]
            keep.append(not any(near))
        out = pd.concat([fetched[keep], manual], ignore_index=True)
    return out.sort_values("ex_date").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Fetching from Yahoo Finance (run on the laptop; the cloud cannot reach Yahoo)
# --------------------------------------------------------------------------------------


def yahoo_actions_frame(symbol: str, splits: pd.Series, dividends: pd.Series) -> pd.DataFrame:
    """Turn yfinance `Ticker.splits` / `Ticker.dividends` series into action rows."""
    rows: list[dict[str, Any]] = []
    for ts, ratio in (splits if splits is not None else pd.Series(dtype=float)).items():
        if ratio and abs(float(ratio) - 1.0) > 1e-6:
            rows.append(
                {
                    "symbol": symbol,
                    "ex_date": pd.Timestamp(ts).date(),
                    "kind": "split",
                    "value": float(ratio),
                    "basis": "",
                    "source": "yahoo",
                }
            )
    for ts, amount in (dividends if dividends is not None else pd.Series(dtype=float)).items():
        if amount and float(amount) > 0:
            rows.append(
                {
                    "symbol": symbol,
                    "ex_date": pd.Timestamp(ts).date(),
                    "kind": "dividend",
                    "value": float(amount),
                    "basis": "current",
                    "source": "yahoo",
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS) if rows else empty_actions()


def fetch_yahoo_actions(symbols: Iterable[str]) -> tuple[pd.DataFrame, list[str]]:
    """Download split, bonus and dividend history for each symbol from Yahoo Finance.

    Returns (table, symbols Yahoo had nothing for).
    """
    import yfinance as yf

    from psx_predictor.collectors.yahoo_collector import YahooCollector

    resolver = YahooCollector()
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for raw in symbols:
        sym = raw.strip().upper()
        try:
            ticker = yf.Ticker(resolver.resolve_yahoo_symbol(sym))
            frame = yahoo_actions_frame(sym, ticker.splits, ticker.dividends)
        except Exception as exc:
            logger.warning(f"[{sym}] Yahoo corporate actions unavailable: {exc}")
            frame = empty_actions()
        if frame.empty:
            missing.append(sym)
        else:
            frames.append(frame)
    table = pd.concat(frames, ignore_index=True) if frames else empty_actions()
    return table, missing


def save_actions(
    table: pd.DataFrame, data_dir: Optional[Path] = None, replace_symbols: Iterable[str] = ()
) -> Path:
    """Write the table, replacing earlier rows for `replace_symbols` and keeping the rest."""
    from psx_predictor.storage.parquet_io import write_parquet_atomic

    path = _actions_file(data_dir)
    if path is None:
        raise RuntimeError("Could not resolve the data directory.")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read(path)
    replace = {s.strip().upper() for s in replace_symbols}
    if not existing.empty and replace:
        existing = existing[~existing["symbol"].isin(replace)]
    combined = table if existing.empty else pd.concat([existing, table], ignore_index=True)
    combined = combined.copy()
    combined["ex_date"] = pd.to_datetime(combined["ex_date"]).dt.date
    combined = combined.sort_values(["symbol", "ex_date", "kind"]).reset_index(drop=True)
    write_parquet_atomic(combined[COLUMNS], path)
    return path


def actions_age_days(data_dir: Optional[Path] = None) -> Optional[float]:
    """Days since the saved table was written, or None when there is none."""
    path = _actions_file(data_dir)
    if path is None or not path.exists():
        return None
    return (dt.datetime.now().timestamp() - path.stat().st_mtime) / 86400.0
