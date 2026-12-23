"""Daily closes of the PSX indices (KSE-100, KMI-30) from SCS Trade.

One request returns any date range, so the full history costs a single call and a daily
update asks only for the last few days.
"""

import datetime
from collections import defaultdict
from typing import Any, Optional

import httpx
from loguru import logger

from psx_predictor.collectors.scs_collector import SCSTradeCollector
from psx_predictor.news.calendar import PKT_TZ, PSXMarketCalendar

SOURCE = "SCS Trade (index history)"

# First session of the saved stock price history is in November 2021.
HISTORY_START = datetime.date(2021, 11, 1)


def clean_index_rows(rows: list[dict[str, Any]]) -> dict[datetime.date, float]:
    """Closes by session from raw SCS index rows, oldest first.

    The feed has a few rows filed under a wrong date: one on a Sunday (day and month
    swapped) and some that repeat another session's close under a second date. When a date
    has two closes, the one that belongs to another session is dropped, and if that does
    not settle it, the close nearest to the session before is kept.
    """
    found: dict[datetime.date, set[float]] = defaultdict(set)
    for row in rows:
        try:
            day = SCSTradeCollector.parse_ms_date(str(row["kse_index_date"]))
            close = round(float(row["kse_index_close"]), 2)
        except (KeyError, TypeError, ValueError):
            continue
        if close > 0 and day.weekday() < 5:
            found[day].add(close)

    single = {c for closes in found.values() if len(closes) == 1 for c in closes}
    out: dict[datetime.date, float] = {}
    last: Optional[float] = None
    for day in sorted(found):
        closes = found[day]
        if len(closes) > 1:
            closes = (closes - single) or closes
        near = last if last is not None else sorted(closes)[0]
        last = min(closes, key=lambda c: abs(c - near))
        out[day] = last
    return out


class SCSIndexCollector:
    """Reads index closes from SCS Trade's historical indices page."""

    ENDPOINT_URL = "https://www.scstrade.com/MarketStatistics/MS_HistoricalIndices.aspx/chart"
    PAGE_URL = "https://www.scstrade.com/MarketStatistics/MS_HistoricalIndices.aspx"
    KSE100 = "KSE 100"
    KMI30 = "KMI 30"
    TIMEOUT = 45.0

    def __init__(self, calendar: Optional[PSXMarketCalendar] = None) -> None:
        self.calendar = calendar or PSXMarketCalendar()

    def _now(self) -> datetime.datetime:
        return datetime.datetime.now(PKT_TZ)

    def fetch(
        self, index_name: str, start: datetime.date, end: datetime.date
    ) -> dict[datetime.date, float]:
        """Closes of one index by session; empty when SCS cannot be read.

        Today's row counts only after the market has closed: before that it is a live value.
        """
        try:
            resp = httpx.post(
                self.ENDPOINT_URL,
                json={
                    "par": index_name,
                    "date1": start.strftime("%d-%b-%Y"),
                    "date2": end.strftime("%d-%b-%Y"),
                },
                headers={**SCSTradeCollector.DEFAULT_HEADERS, "Referer": self.PAGE_URL},
                timeout=self.TIMEOUT,
            )
            resp.raise_for_status()
            rows = resp.json().get("d")
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(f"Could not read {index_name} from SCS Trade: {e}")
            return {}
        if not isinstance(rows, list):
            logger.warning(f"SCS Trade returned no {index_name} rows.")
            return {}
        now = self._now()
        close_time = self.calendar.close_time(now.date())
        closes = clean_index_rows(rows)
        return {
            day: value
            for day, value in closes.items()
            if start <= day <= end and (day < now.date() or now >= close_time)
        }
