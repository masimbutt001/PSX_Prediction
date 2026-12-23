"""Coming dividends, bonus shares, right issues and meetings, from SCS Trade.

Two small requests per daily run cover every PSX company: the list of ex-dates and the list
of meetings. The ex-date is the first day on which a buyer no longer gets the payout.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import httpx
import pandas as pd

from psx_predictor.collectors.scs_collector import SCSTradeCollector
from psx_predictor.news.calendar import PKT_TZ, PSXMarketCalendar
from psx_predictor.processing.known_actions import ACTIONS_FILENAME
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

PAGE = "https://www.scstrade.com/MarketStatistics/{name}.aspx"
PAYOUTS_PAGE = "MS_xDates"
MEETINGS_PAGE = "MS_BoardMeetings"
TIMEOUT = 45.0
PAUSE_SECONDS = 3.0

PAYOUT_KEY = ["symbol", "ex_date"]
MEETING_KEY = ["symbol", "date"]
PAYOUT_COLUMNS = ["symbol", "company", "ex_date", "dividend_pct", "bonus_pct", "right_pct"]
MEETING_COLUMNS = ["symbol", "company", "date", "time", "place", "period"]
SEEN = ["first_seen", "last_seen"]

# A shareholders' meeting is called at least three weeks before it takes place.
_NOTICE_DAYS = 60
_GENERAL_MEETING = re.compile(r"\b(?:general\s+meeting|agm|eogm?)\b", re.IGNORECASE)
_AFTERWARDS = re.compile(r"\b(?:resolutions?|revoked|result of)\b", re.IGNORECASE)


def _percent(value: Any) -> Optional[float]:
    match = re.search(r"\d+(?:\.\d+)?", str(value or "").replace(",", ""))
    number = float(match.group()) if match else 0.0
    return number or None


def parse_payouts(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Dividends, bonus shares and right issues in percent of the face value."""
    rows = []
    for record in records:
        try:
            day = dt.datetime.strptime(str(record["bm_bc_exp"]).strip(), "%d %b %Y").date()
        except (KeyError, ValueError):
            continue
        parts = [_percent(record.get(k)) for k in ("bm_dividend", "bm_bonus", "bm_right_per")]
        symbol = str(record.get("company_code") or "").strip().upper()
        if symbol and any(parts):
            company = " ".join(str(record.get("company_name") or "").split())
            rows.append([symbol, company, day.isoformat(), *parts])
    out = pd.DataFrame(rows, columns=PAYOUT_COLUMNS)
    return out.drop_duplicates(subset=PAYOUT_KEY, keep="first").reset_index(drop=True)


def _clock(value: Any) -> str:
    """'11.00 A.M' as '11:00 AM' and '12.00 Noon' as '12:00 noon'."""
    text = " ".join(str(value or "").split())
    match = re.fullmatch(r"(\d{1,2})[.:](\d{2})\s*(a\.?m\.?|p\.?m\.?|noon)", text, re.IGNORECASE)
    if match is None:
        return text
    half = match.group(3).replace(".", "").lower()
    return f"{int(match.group(1))}:{match.group(2)} {half if half == 'noon' else half.upper()}"


def parse_meetings(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Meetings with day, time and place; `period` is set when results are on the agenda."""
    rows = []
    for record in records:
        try:
            day = SCSTradeCollector.parse_ms_date(str(record["bm_date"]))
        except (KeyError, ValueError):
            continue
        symbol = str(record.get("company_code") or "").strip().upper()
        if symbol:
            company, place, period = (
                " ".join(str(record.get(k) or "").split())
                for k in ("company_name", "bm_place", "bm_quarter_number")
            )
            clock = _clock(record.get("bm_time"))
            rows.append([symbol, company, day.isoformat(), clock, place.title(), period])
    out = pd.DataFrame(rows, columns=MEETING_COLUMNS)
    return out.drop_duplicates(subset=MEETING_KEY, keep="first").reset_index(drop=True)


def _fetch(client: httpx.Client, name: str) -> list[dict[str, Any]]:
    page = PAGE.format(name=name)
    body = {"par": "", "_search": False, "nd": int(time.time() * 1000), "rows": 30, "page": 1}
    resp = client.post(
        f"{page}/chartact",
        json={**body, "sidx": "", "sord": "asc"},
        headers={**SCSTradeCollector.DEFAULT_HEADERS, "Referer": page},
    )
    resp.raise_for_status()
    records = resp.json().get("d")
    if not isinstance(records, list):
        raise ValueError(f"SCS Trade sent no list for {name}")
    return records


def payouts_file(paths: dict[str, Path]) -> Path:
    return paths["processed_companies"] / "payouts.parquet"


def meetings_file(paths: dict[str, Path]) -> Path:
    return paths["processed_companies"] / "meetings.parquet"


def _load(file: Path, columns: list[str]) -> pd.DataFrame:
    return read_parquet(file) if file.exists() else pd.DataFrame(columns=[*columns, *SEEN])


def load_payouts(paths: dict[str, Path]) -> pd.DataFrame:
    return _load(payouts_file(paths), PAYOUT_COLUMNS)


def load_meetings(paths: dict[str, Path]) -> pd.DataFrame:
    return _load(meetings_file(paths), MEETING_COLUMNS)


def _merge(old: pd.DataFrame, fresh: pd.DataFrame, key: list[str], seen: str) -> pd.DataFrame:
    """Keep past events, take over new ones and remember when each was last listed."""
    first = {tuple(r[key]): r["first_seen"] for _, r in old.iterrows()}
    keys = [tuple(r) for r in fresh[key].itertuples(index=False)]
    fresh = fresh.assign(first_seen=[first.get(k, seen) for k in keys], last_seen=seen)
    combined = fresh if old.empty else pd.concat([old, fresh], ignore_index=True)
    combined = combined.drop_duplicates(subset=key, keep="last")
    return combined.sort_values([key[1], "symbol"], ascending=[False, True], ignore_index=True)


def update_events(
    paths: dict[str, Path],
    client: Optional[httpx.Client] = None,
    now: Optional[dt.datetime] = None,
    pause: float = PAUSE_SECONDS,
) -> dict[str, int]:
    """Read both lists once and save them. Returns how many entries each one had."""
    seen = (now or dt.datetime.now(PKT_TZ)).isoformat(timespec="seconds")
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT)
    try:
        payouts = parse_payouts(_fetch(client, PAYOUTS_PAGE))
        time.sleep(pause)
        meetings = parse_meetings(_fetch(client, MEETINGS_PAGE))
    finally:
        if own:
            client.close()
    for file, old, fresh, key in (
        (payouts_file(paths), load_payouts(paths), payouts, PAYOUT_KEY),
        (meetings_file(paths), load_meetings(paths), meetings, MEETING_KEY),
    ):
        if not fresh.empty:
            write_parquet_atomic(_merge(old, fresh, key, seen), file)
    return {"payouts": len(payouts), "meetings": len(meetings)}


def _still_listed(events: pd.DataFrame) -> pd.DataFrame:
    """Entries of the newest list; one that disappeared was moved or called off."""
    return events[events["last_seen"] == events["last_seen"].max()] if len(events) else events


def face_values(paths: dict[str, Path], payouts: pd.DataFrame) -> dict[str, float]:
    """Face value per share, which the percentages refer to. It is not Rs 10 everywhere.

    Worked out from payouts whose amount in rupees is saved as well (the price adjustment
    file). Stocks without such a match are left out rather than guessed.
    """
    file = paths["processed_corporate_actions"] / ACTIONS_FILENAME
    if not file.exists() or payouts.empty:
        return {}
    actions = read_parquet(file)
    paid = actions[actions["kind"] == "dividend"]
    amounts = {
        (r.symbol, str(r.ex_date)[:10]): float(r.value) for r in paid.itertuples(index=False)
    }
    found: dict[str, float] = {}
    for row in payouts.sort_values("ex_date").itertuples(index=False):
        amount = amounts.get((row.symbol, row.ex_date))
        if amount and pd.notna(row.dividend_pct):
            value = amount / float(row.dividend_pct) * 100.0
            if abs(value - round(value)) < 0.02 and round(value) >= 1:
                found[str(row.symbol)] = float(round(value))
    return found


def payout_text(row: Any, face: Optional[float] = None) -> str:
    """'Dividend Rs 5.00 per share (50%)', 'Bonus shares 42%' or 'Right issue 20.4%'."""
    parts = []
    if pd.notna(row.dividend_pct):
        pct = f"{row.dividend_pct:g}%"
        parts.append(
            f"Dividend Rs {row.dividend_pct * face / 100:,.2f} per share ({pct})"
            if face
            else f"Dividend {pct} of the face value"
        )
    if pd.notna(row.bonus_pct):
        parts.append(f"Bonus shares {row.bonus_pct:g}%")
    if pd.notna(row.right_pct):
        parts.append(f"Right issue {row.right_pct:g}%")
    return " and ".join(parts)


def _meeting_kind(row: Any, notices: pd.DataFrame) -> tuple[str, str]:
    if row.period:
        return "results", f"Board meets on the results ({row.period})"
    day = dt.date.fromisoformat(row.date)
    own = notices[notices["symbol"] == row.symbol] if len(notices) else notices
    for notice in own.itertuples(index=False):
        early = 0 <= (day - notice.day).days <= _NOTICE_DAYS
        if early and _GENERAL_MEETING.search(notice.title) and not _AFTERWARDS.search(notice.title):
            return "meeting", "Shareholders' meeting"
    return "meeting", "Meeting of the board or the shareholders"


def coming_up(
    paths: dict[str, Path],
    symbols: Iterable[str],
    today: dt.date,
    notices: Optional[pd.DataFrame] = None,
    days: int = 60,
) -> pd.DataFrame:
    """Events of these stocks from today on: date, symbol, kind, what and a short note."""
    wanted, last = set(symbols), (today + dt.timedelta(days=days)).isoformat()
    first = today.isoformat()
    notices = pd.DataFrame(columns=["symbol", "title", "day"]) if notices is None else notices
    sessions = PSXMarketCalendar()
    rows: list[dict[str, str]] = []

    payouts = load_payouts(paths)
    faces = face_values(paths, payouts)
    for row in _still_listed(payouts).itertuples(index=False):
        if row.symbol in wanted and first <= row.ex_date <= last:
            buy_by = sessions.previous_trading_day(dt.date.fromisoformat(row.ex_date))
            rows.append(
                {
                    "date": row.ex_date,
                    "symbol": row.symbol,
                    "kind": "payout",
                    "what": payout_text(row, faces.get(row.symbol)),
                    "note": f"Only for shares bought by {buy_by:%a} {buy_by.day} {buy_by:%b}",
                }
            )
    for row in _still_listed(load_meetings(paths)).itertuples(index=False):
        if row.symbol in wanted and first <= row.date <= last:
            kind, what = _meeting_kind(row, notices)
            rows.append(
                {
                    "date": row.date,
                    "symbol": row.symbol,
                    "kind": kind,
                    "what": what,
                    "note": ", ".join(p for p in (row.time, row.place) if p),
                }
            )
    out = pd.DataFrame(rows, columns=["date", "symbol", "kind", "what", "note"])
    return out.sort_values(["date", "symbol"], ignore_index=True)


def past_payouts(
    paths: dict[str, Path], symbols: Iterable[str], today: dt.date, closes: dict[str, pd.Series]
) -> pd.DataFrame:
    """Payouts of these stocks that have gone ex, newest first, with the yield.

    `closes` holds unadjusted closing prices by ISO date; the yield uses the last close
    before the ex-date.
    """
    payouts = load_payouts(paths)
    faces = face_values(paths, payouts)
    wanted = set(symbols)
    rows = []
    for row in payouts.itertuples(index=False):
        if row.symbol not in wanted or row.ex_date > today.isoformat():
            continue
        face = faces.get(row.symbol)
        rupees = row.dividend_pct * face / 100 if face and pd.notna(row.dividend_pct) else None
        series = closes.get(row.symbol, pd.Series(dtype=float))
        before = series[series.index < row.ex_date]
        price = float(before.iloc[-1]) if len(before) else None
        rows.append(
            {
                "symbol": row.symbol,
                "ex_date": row.ex_date,
                "what": payout_text(row, face),
                "rupees": rupees,
                "yield": rupees / price if rupees and price else None,
            }
        )
    out = pd.DataFrame(rows, columns=["symbol", "ex_date", "what", "rupees", "yield"])
    return out.sort_values(["ex_date", "symbol"], ascending=[False, True], ignore_index=True)
