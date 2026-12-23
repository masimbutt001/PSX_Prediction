"""Which stocks were in the KMI-30 index on any day since November 2021.

PSX changes the KMI-30 list a few times a year. A test that uses today's list for past
years only looks at companies that did well enough to be in it now, so its results are
too good. PSX publishes the full list for every session as a small Excel file; this module
keeps the lists on this computer and finds the exact session of each change.

PSX is asked for one file at a time with a pause between files. Two failures in a row stop
the download; what was read so far is kept and the next run carries on from there.
"""

import datetime
import io
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import pandas as pd
from loguru import logger

from psx_predictor.macro.index_collector import HISTORY_START
from psx_predictor.news.calendar import PKT_TZ, PSXMarketCalendar
from psx_predictor.processing.updater import last_completed_session
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

FILE_URL = "https://dps.psx.com.pk/download/indhist/{day}.xls"
SHEET = "KMI-30"
INDEX_SIZE = 30
# About one list every two months; a change between two lists is then narrowed down.
ANCHOR_SESSIONS = 40
_XLS_MAGIC = b"\xd0\xcf\x11\xe0"
# PSX adds these letters to a symbol on ex-dividend, ex-bonus and ex-rights days.
_EX_SUFFIX = re.compile(r"X[DBR]$")


class IndexFileError(RuntimeError):
    """PSX could not be reached or sent something that is not an index file."""


@dataclass(frozen=True)
class ListChange:
    """One change of the KMI-30 list; ``day`` is the first session with the new list."""

    day: datetime.date
    added: tuple[str, ...]
    removed: tuple[str, ...]


@dataclass
class MembersUpdate:
    """What one download run did."""

    fetched: int = 0
    no_file: int = 0
    errors: list[str] = field(default_factory=list)


def parse_index_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    """Symbols, names and weights from the raw KMI-30 sheet (read without a header)."""
    text = sheet.astype(str).apply(lambda col: col.str.strip().str.upper())
    header = next((i for i in range(len(text)) if "SYMBOL" in set(text.iloc[i])), None)
    if header is None:
        raise IndexFileError("The index file has no SYMBOL column.")
    names = list(text.iloc[header])
    body = sheet.iloc[header + 1 :]
    symbols = text.iloc[header + 1 :, names.index("SYMBOL")]
    out = pd.DataFrame({"symbol": symbols.str.replace(_EX_SUFFIX, "", regex=True)})
    company = names.index("COMPANY") if "COMPANY" in names else None
    out["company"] = body.iloc[:, company].astype(str).str.strip() if company is not None else ""
    weight = next((i for i, n in enumerate(names) if "WT" in n), None)
    out["weight_pct"] = (
        pd.to_numeric(body.iloc[:, weight], errors="coerce") if weight is not None else np.nan
    )
    out = out[out["symbol"].str.fullmatch(r"[A-Z][A-Z0-9]{1,9}") & (out["symbol"] != "NAN")]
    if out["weight_pct"].notna().any():
        out = out[out["weight_pct"].notna()]
    return out.drop_duplicates("symbol").reset_index(drop=True)


class KMI30Members:
    """The saved KMI-30 lists and the questions asked of them."""

    PAUSE = 10.0
    BACKOFF = 60.0

    def __init__(
        self,
        storage_paths: dict[str, Path],
        calendar: Optional[PSXMarketCalendar] = None,
    ) -> None:
        self.file = storage_paths["processed_index"] / "kmi30_lists.parquet"
        self.calendar = calendar or PSXMarketCalendar()
        self._cached: Optional[tuple[int, dict[datetime.date, frozenset[str]]]] = None

    # ------------------------------------------------------------------ reading

    def load(self) -> pd.DataFrame:
        """Every saved list: date, symbol, company, weight_pct."""
        if not self.file.exists():
            return pd.DataFrame(columns=["date", "symbol", "company", "weight_pct"])
        df = read_parquet(self.file)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df.sort_values(["date", "symbol"]).reset_index(drop=True)

    def lists(self) -> dict[datetime.date, frozenset[str]]:
        """Saved lists by session, oldest first."""
        stamp = self.file.stat().st_mtime_ns if self.file.exists() else 0
        if self._cached is None or self._cached[0] != stamp:
            by_day = self.load().groupby("date", sort=True)
            self._cached = (stamp, {day: frozenset(g["symbol"]) for day, g in by_day})
        return self._cached[1]

    def changes(self) -> list[ListChange]:
        """Each change of the list, oldest first."""
        lists = list(self.lists().items())
        return [
            ListChange(day, tuple(sorted(new - old)), tuple(sorted(old - new)))
            for (_, old), (day, new) in zip(lists, lists[1:], strict=False)
            if new != old
        ]

    def ever_members(self) -> list[str]:
        """Every stock that was in the index at some time."""
        return sorted({s for members in self.lists().values() for s in members})

    def member_mask(self, symbol: str, days: Iterable[Any]) -> Optional[np.ndarray]:
        """For each day, whether the stock was in the index; None without saved lists.

        A list counts from its own session until the next saved one. Days before the
        first list use the first list.
        """
        lists = self.lists()
        if not lists:
            return None
        starts = np.array([np.datetime64(d) for d in lists])
        inside = np.array([symbol.upper() in members for members in lists.values()])
        when = pd.to_datetime(pd.Series(list(days))).to_numpy().astype("datetime64[D]")
        at = np.searchsorted(starts, when, side="right") - 1
        return np.asarray(inside[np.clip(at, 0, None)], dtype=bool)

    def universe_warning(self, followed: Iterable[str]) -> Optional[str]:
        """A sentence when the stocks the app follows are not the newest KMI-30 list."""
        lists = self.lists()
        if not lists:
            return None
        newest = list(lists.values())[-1]
        ours = {s.upper() for s in followed}
        if newest == ours:
            return None
        changes = self.changes()
        when = f" on {changes[-1].day:%d %B %Y}" if changes else ""
        joined = ", ".join(sorted(newest - ours)) or "none"
        left = ", ".join(sorted(ours - newest)) or "none"
        return (
            f"PSX changed the KMI-30 list{when}. New: {joined}. Left: {left}. "
            "Update config/stocks.yaml to follow the new list."
        )

    # -------------------------------------------------------------- downloading

    def fetch_day(self, day: datetime.date) -> Optional[pd.DataFrame]:
        """The list of one session, or None when PSX has no file for that day."""
        try:
            resp = httpx.get(FILE_URL.format(day=day.isoformat()), timeout=60.0)
        except httpx.HTTPError as e:
            raise IndexFileError(f"{day}: {e.__class__.__name__}") from e
        if resp.status_code == 404:
            return None
        if resp.status_code != 200 or not resp.content.startswith(_XLS_MAGIC):
            raise IndexFileError(f"{day}: PSX answered {resp.status_code} without an index file")
        sheet = pd.read_excel(
            io.BytesIO(resp.content), sheet_name=SHEET, header=None, engine="xlrd"
        )
        rows = parse_index_sheet(sheet)
        if not INDEX_SIZE - 2 <= len(rows) <= INDEX_SIZE + 2:
            raise IndexFileError(f"{day}: the KMI-30 list has {len(rows)} stocks")
        return rows.assign(date=day)

    def _save(self, rows: pd.DataFrame) -> None:
        saved = self.load()
        both = rows if saved.empty else pd.concat([saved, rows], ignore_index=True)
        both = both.drop_duplicates(["date", "symbol"], keep="last")
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(
            both[["date", "symbol", "company", "weight_pct"]].sort_values(["date", "symbol"]),
            self.file,
        )
        self._cached = None

    def _next_day(
        self, sessions: list[datetime.date], skip: set[datetime.date]
    ) -> Optional[datetime.date]:
        """The next list worth asking for: the newest, then gaps, then the day of a change."""
        have = self.lists()
        position = {d: i for i, d in enumerate(sessions)}
        held = sorted(position[d] for d in have if d in position)
        if sessions[-1] not in have and sessions[-1] not in skip:
            return sessions[-1]
        for i in range(0, len(sessions), ANCHOR_SESSIONS):
            if any(abs(i - h) <= ANCHOR_SESSIONS // 2 for h in held):
                continue
            tries = [d for d in sessions[i : i + 5] if d not in skip]
            if tries:
                return tries[0]
        for a, b in zip(held, held[1:], strict=False):
            if have[sessions[a]] != have[sessions[b]]:
                between = [d for d in sessions[a + 1 : b] if d not in skip]
                if between:
                    return between[len(between) // 2]
        return None

    def update(
        self,
        since: datetime.date = HISTORY_START,
        until: Optional[datetime.date] = None,
        max_files: Optional[int] = None,
        progress: Optional[Callable[[datetime.date], None]] = None,
    ) -> MembersUpdate:
        """Download the lists that are missing, one at a time, and save each one."""
        now = datetime.datetime.now(PKT_TZ)
        end = until or last_completed_session(now.date(), now=now)
        sessions = self.calendar.get_trading_days_between(since, end)
        result = MembersUpdate()
        skip: set[datetime.date] = set()
        failures = 0
        while sessions and (max_files is None or result.fetched < max_files):
            day = self._next_day(sessions, skip)
            if day is None:
                break
            if result.fetched or skip:
                time.sleep(self.BACKOFF if failures else self.PAUSE)
            if progress:
                progress(day)
            try:
                rows = self.fetch_day(day)
            except IndexFileError as e:
                logger.warning(f"KMI-30 list: {e}")
                result.errors.append(str(e))
                failures += 1
                skip.add(day)
                if failures >= 2:
                    break
                continue
            failures = 0
            if rows is None:
                result.no_file += 1
                skip.add(day)
                continue
            result.fetched += 1
            self._save(rows)
        return result

    def age_days(self, today: datetime.date) -> Optional[int]:
        """Days since the newest saved list; None without lists."""
        lists = self.lists()
        return (today - max(lists)).days if lists else None
