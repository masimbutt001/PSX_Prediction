"""Futures positioning from the PSX daily market summary files.

PSX publishes one file per session at ``/download/mkt_summary/YYYY-MM-DD.Z`` (a zip or
gzip holding a pipe-separated list, no header)::

    DATE|SYMBOL|SECTOR|NAME|OPEN|HIGH|LOW|CLOSE|VOLUME|LDCP|||

Every stock with a deliverable futures contract also has rows such as ``OGDC-DECB`` or
``OGDC-JAN`` (``-CJAN`` is cash-settled). Leveraged traders and institutions that want
exposure fast use these contracts, so two numbers per stock say something about
positioning:

- **Futures share:** futures volume as a share of futures plus ready-market volume. A
  jump means the action has moved to leverage.
- **Basis:** the most active deliverable contract's close over the ready close, minus 1.
  Buyers paying up for futures push it above its usual level; heavy futures selling
  pushes it below.

PSX does not publish open interest, so this is volume and price only.
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
from loguru import logger

BASE_URL = "https://dps.psx.com.pk"
SUMMARY_URL = BASE_URL + "/download/mkt_summary/{date}.Z"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "*/*",
}
COLUMNS = ["date", "symbol", "sector", "name", "open", "high", "low", "close", "volume", "ldcp"]
MONTHS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"
FUTURES_RE = re.compile(
    rf"^(?P<under>[A-Z0-9]+)-(?P<cash>C?)(?P<month>{MONTHS})(?P<series>[A-Z]?)$"
)
DEFAULT_SINCE = dt.date(2022, 9, 1)
WINDOW = 20


# --------------------------------------------------------------------------- parsing


def decompress(blob: bytes) -> str:
    """Text of a market summary download (zip, gzip or plain)."""
    if blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names:
                return ""
            pick = next((n for n in names if n.lower().endswith(".lis")), names[0])
            return zf.read(pick).decode("latin-1")
    if blob[:2] == b"\x1f\x8b":
        return gzip.decompress(blob).decode("latin-1")
    return blob.decode("latin-1")


def parse_summary(text: str) -> pd.DataFrame:
    """Rows of one market summary file as a typed frame (bad lines skipped)."""
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 10 or not parts[1]:
            continue
        try:
            day = dt.datetime.strptime(parts[0], "%d%b%Y").date()
            nums = [float(x.replace(",", "")) if x else np.nan for x in parts[4:10]]
        except ValueError:
            continue
        rows.append([day, parts[1].upper(), parts[2], parts[3], *nums])
    return pd.DataFrame(rows, columns=COLUMNS)


def split_futures(
    summary: pd.DataFrame, underlyings: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """Futures rows plus the ready-market row of each underlying, for one or more days.

    Columns: date, underlying, contract (None for the ready row), cash_settled, close,
    volume, ldcp.
    """
    if summary.empty:
        return pd.DataFrame(
            columns=["date", "underlying", "contract", "cash_settled", "close", "volume", "ldcp"]
        )
    m = summary["symbol"].str.extract(FUTURES_RE)
    fut = summary[m["under"].notna()].copy()
    fut["underlying"] = m.loc[fut.index, "under"]
    fut["contract"] = fut["symbol"]
    fut["cash_settled"] = m.loc[fut.index, "cash"].eq("C")
    wanted = set(fut["underlying"])
    if underlyings is not None:
        wanted &= {u.upper() for u in underlyings}
        fut = fut[fut["underlying"].isin(wanted)]
    spot = summary[summary["symbol"].isin(wanted)].copy()
    spot["underlying"] = spot["symbol"]
    spot["contract"] = None
    spot["cash_settled"] = False
    cols = ["date", "underlying", "contract", "cash_settled", "close", "volume", "ldcp"]
    return pd.concat([spot[cols], fut[cols]], ignore_index=True)


# ------------------------------------------------------------------------ positioning


def positioning(rows: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Daily futures positioning for one stock, indexed by session date.

    Columns: spot_close, spot_volume, fut_volume, front_contract, fut_close, fut_share,
    fut_share_rel (futures share over its 20-session average), basis, basis_z (basis in
    standard deviations from its 20-session mean), and ``reading``.
    """
    sym = symbol.upper()
    r = rows[rows["underlying"] == sym]
    if r.empty:
        return pd.DataFrame()
    spot = r[r["contract"].isna()].drop_duplicates("date", keep="last").set_index("date")
    fut = r[r["contract"].notna()]
    if spot.empty or fut.empty:
        return pd.DataFrame()
    vol = fut.groupby("date")["volume"].sum()
    deliver = fut[~fut["cash_settled"].astype(bool) & (fut["volume"] > 0)]
    front = deliver.sort_values(["date", "volume"]).drop_duplicates("date", keep="last")
    front = front.set_index("date")
    out = pd.DataFrame(index=spot.index.sort_values())
    out.index.name = "trade_date"
    out["spot_close"] = spot["close"]
    out["spot_volume"] = spot["volume"].fillna(0.0)
    out["fut_volume"] = vol.reindex(out.index).fillna(0.0)
    out["front_contract"] = front["contract"].reindex(out.index)
    out["fut_close"] = front["close"].reindex(out.index)
    total = (out["spot_volume"] + out["fut_volume"]).replace(0.0, np.nan)
    out["fut_share"] = out["fut_volume"] / total
    avg = out["fut_share"].shift(1).rolling(WINDOW, min_periods=10).mean()
    out["fut_share_rel"] = out["fut_share"] / avg.replace(0.0, np.nan)
    out["basis"] = out["fut_close"] / out["spot_close"].replace(0.0, np.nan) - 1.0
    b = out["basis"]
    mu = b.shift(1).rolling(WINDOW, min_periods=10).mean()
    sd = b.shift(1).rolling(WINDOW, min_periods=10).std()
    out["basis_z"] = (b - mu) / sd.replace(0.0, np.nan)
    out["ret"] = out["spot_close"].pct_change()
    out["reading"] = [
        _reading(s, z, ret)
        for s, z, ret in zip(out["fut_share_rel"], out["basis_z"], out["ret"], strict=True)
    ]
    return out


def _reading(share_rel: float, basis_z: float, ret: float) -> str:
    if pd.isna(share_rel) or pd.isna(basis_z):
        return ""
    heavy = share_rel >= 1.5
    if heavy and basis_z >= 1.0 and (pd.isna(ret) or ret >= 0):
        return "Leveraged buying"
    if heavy and basis_z <= -1.0 and (pd.isna(ret) or ret <= 0):
        return "Leveraged selling"
    if basis_z >= 1.5:
        return "Futures at a premium"
    if basis_z <= -1.5:
        return "Futures at a discount"
    if heavy:
        return "Busy futures"
    return "Normal"


def latest_positioning(frame: pd.DataFrame) -> dict[str, Any]:
    """The last session of `positioning` as a dict (empty when there is none)."""
    if frame is None or frame.empty:
        return {}
    last = frame.iloc[-1]
    recent = frame.tail(10)
    return {
        "date": frame.index[-1],
        "front_contract": last["front_contract"],
        "fut_volume": float(last["fut_volume"]),
        "fut_share": None if pd.isna(last["fut_share"]) else float(last["fut_share"]),
        "fut_share_rel": None if pd.isna(last["fut_share_rel"]) else float(last["fut_share_rel"]),
        "basis": None if pd.isna(last["basis"]) else float(last["basis"]),
        "basis_z": None if pd.isna(last["basis_z"]) else float(last["basis_z"]),
        "reading": str(last["reading"]),
        "leveraged_buying_10d": int((recent["reading"] == "Leveraged buying").sum()),
        "leveraged_selling_10d": int((recent["reading"] == "Leveraged selling").sum()),
    }


# ------------------------------------------------------------------------ storage


@dataclass
class FuturesStore:
    """Downloads market summary files and keeps the futures rows in one parquet file."""

    paths: dict[str, Path]
    client: Any = None
    # Be gentle with PSX: one request at a time, a pause between requests, and a longer
    # wait after each failure (doubling up to `max_backoff`).
    pause: float = 2.0
    max_backoff: float = 120.0
    timeout: float = 30.0
    _state: dict[str, list[str]] = field(default_factory=dict)

    @property
    def rows_file(self) -> Path:
        return self.paths["processed_flows"] / "futures_rows.parquet"

    @property
    def state_file(self) -> Path:
        return self.paths["processed_flows"] / "market_summary_dates.json"

    def load_rows(self) -> pd.DataFrame:
        from psx_predictor.quant.data import read_or_empty

        return read_or_empty(self.rows_file)

    def _load_state(self) -> dict[str, list[str]]:
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"fetched": [], "missing": []}

    def fetch_day(self, day: dt.date) -> Optional[pd.DataFrame]:
        """Parsed summary for one session, or None when PSX has no file (holiday)."""
        import httpx

        client = self.client or httpx.Client(
            headers=HEADERS, timeout=self.timeout, follow_redirects=True
        )
        try:
            resp = client.get(SUMMARY_URL.format(date=day.isoformat()))
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return parse_summary(decompress(resp.content))
        finally:
            if self.client is None:
                client.close()

    def update(
        self,
        since: Optional[dt.date] = None,
        until: Optional[dt.date] = None,
        underlyings: Optional[Iterable[str]] = None,
        retry_missing_days: int = 5,
        max_days: Optional[int] = None,
        save_every: int = 20,
        progress: Optional[Callable[[int, int, dt.date], None]] = None,
    ) -> dict[str, Any]:
        """Fetch every weekday in [since, until] not stored yet, newest first.

        Results are saved every `save_every` sessions, so a stopped run keeps what it
        fetched. `progress(done, total, day)` is called before each download.

        Days PSX had no file for are remembered and only retried when they are within
        `retry_missing_days` of today (a file can appear late in the evening).
        """
        from psx_predictor.storage.parquet_io import write_parquet_atomic

        today = dt.date.today()
        until = min(until or today, today)
        state = self._load_state()
        fetched = set(state.get("fetched", []))
        missing = set(state.get("missing", []))
        if since is None:
            stored = sorted(fetched)
            since = (
                dt.date.fromisoformat(stored[-1]) - dt.timedelta(days=7)
                if stored
                else DEFAULT_SINCE
            )
        recent_cut = today - dt.timedelta(days=retry_missing_days)
        days = [
            d.date()
            for d in pd.bdate_range(since, until)
            if d.date().isoformat() not in fetched
            and (d.date().isoformat() not in missing or d.date() >= recent_cut)
        ]
        if max_days is not None:
            days = days[:max_days]
        days.sort(reverse=True)  # newest first, so recent sessions are usable soonest
        pending: list[pd.DataFrame] = []
        errors: list[str] = []
        n_missing = n_stored = 0

        def flush() -> None:
            if pending:
                rows = pd.concat([self.load_rows(), *pending], ignore_index=True)
                rows["contract"] = rows["contract"].astype(object)
                rows = rows.drop_duplicates(["date", "underlying", "contract"], keep="last")
                rows = rows.sort_values(["underlying", "date"]).reset_index(drop=True)
                self.rows_file.parent.mkdir(parents=True, exist_ok=True)
                write_parquet_atomic(rows, self.rows_file)
                pending.clear()
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(
                json.dumps({"fetched": sorted(fetched), "missing": sorted(missing)}),
                encoding="utf-8",
            )

        wait = self.pause
        for i, day in enumerate(days):
            if progress is not None:
                progress(i, len(days), day)
            try:
                summary = self.fetch_day(day)
            except Exception as exc:  # network trouble: keep going, retry next run
                errors.append(f"{day}: {exc}")
                logger.warning(f"Market summary {day} failed: {exc}")
                if len(errors) >= 5 and not n_stored:
                    break
                wait = min(max(wait, self.pause, 1.0) * 2, self.max_backoff)
                if self.pause:
                    time.sleep(wait)
                continue
            wait = self.pause
            if summary is None:
                missing.add(day.isoformat())
                n_missing += 1
            else:
                part = split_futures(summary, underlyings)
                if not part.empty:
                    pending.append(part)
                    n_stored += 1
                fetched.add(day.isoformat())
                missing.discard(day.isoformat())
            if (i + 1) % save_every == 0:
                flush()
            if self.pause and i < len(days) - 1:
                time.sleep(self.pause)
        flush()
        return {
            "requested": len(days),
            "stored": n_stored,
            "no_file": n_missing,
            "errors": errors,
            "first": min(days) if days else None,
            "last": max(days) if days else None,
        }


# ------------------------------------------------------------------------ backtest


def signal_test(
    frames: dict[str, pd.DataFrame],
    horizons: Iterable[int] = (5, 10, 20),
    split_date: Optional[Any] = None,
) -> pd.DataFrame:
    """Did futures readings come before better or worse returns than usual?

    Per period (early, later, all), horizon and reading: sessions, average forward return
    of the ready price, and the excess over that stock's own average. Also the rank AUC
    of ``basis_z`` for a rise, in the ``auc`` column of the rows with reading
    "AUC basis_z" (0.5 = no signal).
    """
    from psx_predictor.backtesting.periods import default_split_date
    from psx_predictor.quant.smart_money import _auc

    horizons = tuple(horizons)
    parts = []
    for sym, f in frames.items():
        if f is None or f.empty:
            continue
        d = f[["reading", "basis_z"]].copy()
        for h in horizons:
            fwd = f["spot_close"].shift(-h) / f["spot_close"] - 1.0
            d[f"fwd_{h}"] = fwd
            d[f"base_{h}"] = fwd.mean()
        d["symbol"] = sym
        d["date"] = list(f.index)
        parts.append(d[d["reading"] != ""])
    if not parts:
        return pd.DataFrame()
    pooled = pd.concat(parts, ignore_index=True)
    split = split_date or default_split_date(pooled["date"])
    periods = {"All": pooled}
    if split is not None:
        periods = {
            "Early": pooled[pooled["date"] < split],
            "Later": pooled[pooled["date"] >= split],
            "All": pooled,
        }
    rows = []
    for period, df in periods.items():
        for h in horizons:
            d = df.dropna(subset=[f"fwd_{h}"])
            for reading, g in d.groupby("reading"):
                rows.append(
                    {
                        "period": period,
                        "horizon": h,
                        "reading": reading,
                        "sessions": len(g),
                        "stocks": g["symbol"].nunique(),
                        "avg_return": g[f"fwd_{h}"].mean(),
                        "excess_vs_usual": (g[f"fwd_{h}"] - g[f"base_{h}"]).mean(),
                        "hit_rate": (g[f"fwd_{h}"] > 0).mean(),
                        "auc": None,
                        "split_date": split,
                    }
                )
            z = d.dropna(subset=["basis_z"])
            rows.append(
                {
                    "period": period,
                    "horizon": h,
                    "reading": "AUC basis_z",
                    "sessions": len(z),
                    "stocks": z["symbol"].nunique(),
                    "avg_return": None,
                    "excess_vs_usual": None,
                    "hit_rate": None,
                    "auc": _auc(z["basis_z"], z[f"fwd_{h}"] > 0),
                    "split_date": split,
                }
            )
    return pd.DataFrame(rows)
