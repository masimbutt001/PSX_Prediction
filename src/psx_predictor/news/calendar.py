"""Pakistan Stock Exchange (PSX) market session calendar and schedule rules."""

import datetime
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import yaml

from psx_predictor.config.loader import find_default_config_dir

# PSX official market operating timezone
PKT_TZ = ZoneInfo("Asia/Karachi")

# Standard Trading Hours (Pakistan Standard Time)
REGULAR_OPEN = datetime.time(9, 15)
REGULAR_CLOSE = datetime.time(15, 30)

FRIDAY_S1_OPEN = datetime.time(9, 15)
FRIDAY_S1_CLOSE = datetime.time(12, 0)
FRIDAY_BREAK_OPEN = datetime.time(12, 0)
FRIDAY_BREAK_CLOSE = datetime.time(14, 30)
FRIDAY_S2_OPEN = datetime.time(14, 30)
FRIDAY_S2_CLOSE = datetime.time(16, 30)

HOLIDAYS_FILENAME = "market_holidays.yaml"

# PSX publishes the year's holiday list around this day (2026's came on 20 January).
HOLIDAY_LIST_DUE = (1, 25)


@dataclass(frozen=True)
class HolidayTable:
    """PSX closed days read from ``config/market_holidays.yaml``."""

    fixed: dict[tuple[int, int], str] = field(default_factory=dict)  # (month, day) -> name
    declared: dict[datetime.date, str] = field(default_factory=dict)  # date -> name
    fixed_since: dict[tuple[int, int], int] = field(default_factory=dict)  # first year closed

    def is_fixed(self, day: datetime.date) -> bool:
        """True on a yearly holiday, from the first year PSX kept it."""
        key = (day.month, day.day)
        return key in self.fixed and day.year >= self.fixed_since.get(key, 0)

    def years_with_list(self) -> set[int]:
        """Years for which the moon-based holidays have been entered."""
        return {d.year for d in self.declared}


@lru_cache(maxsize=8)
def _read_holidays(path: str, mtime_ns: int) -> HolidayTable:
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    fixed: dict[tuple[int, int], str] = {}
    since: dict[tuple[int, int], int] = {}
    for row in raw.get("fixed") or []:
        month, day = str(row["day"]).split("-")
        fixed[(int(month), int(day))] = str(row.get("name", "Holiday"))
        if row.get("since"):
            since[(int(month), int(day))] = int(row["since"])
    declared: dict[datetime.date, str] = {}
    for rows in (raw.get("declared") or {}).values():
        for row in rows or []:
            day_iso = datetime.date.fromisoformat(str(row["date"]))
            declared[day_iso] = str(row.get("name", "Holiday"))
    return HolidayTable(fixed=fixed, declared=declared, fixed_since=since)


def load_holidays(holidays_file: Optional[Path] = None) -> HolidayTable:
    """Read the PSX holiday table. The file is read again only when it changes.

    Raises:
        FileNotFoundError: If the file is missing. Running without it would treat every
            holiday as a trading day.
    """
    path = holidays_file or (find_default_config_dir() / HOLIDAYS_FILENAME)
    if not path.exists():
        raise FileNotFoundError(
            f"PSX holiday file not found: {path}. "
            f"Restore it from the repository's config/{HOLIDAYS_FILENAME}."
        )
    return _read_holidays(str(path), path.stat().st_mtime_ns)


def holiday_list_warning(
    today: datetime.date, table: Optional[HolidayTable] = None
) -> Optional[str]:
    """A warning when this year's Eid, Ashura and Eid Milad dates have not been entered."""
    holidays = table or load_holidays()
    if today.year in holidays.years_with_list():
        return None
    if (today.month, today.day) < HOLIDAY_LIST_DUE:
        return None
    return (
        f"The PSX holiday list for {today.year} is not entered yet. Add the Eid, Ashura and "
        f"Eid Milad-un-Nabi dates to config/{HOLIDAYS_FILENAME}."
    )


class PSXMarketCalendar:
    """PSX market session calendar managing trading hours, Friday split schedules, and holidays."""

    def __init__(
        self,
        custom_holidays: Optional[set[datetime.date]] = None,
        holidays_file: Optional[Path] = None,
    ) -> None:
        """Initialize the PSX market calendar.

        Args:
            custom_holidays: Optional set of extra holiday dates to merge.
            holidays_file: Holiday YAML file. Defaults to ``<config dir>/market_holidays.yaml``.
        """
        self.tz = PKT_TZ
        self.table = load_holidays(holidays_file)
        self._holidays: set[datetime.date] = set(self.table.declared)
        if custom_holidays:
            self._holidays.update(custom_holidays)

    def add_holiday(self, holiday_date: datetime.date) -> None:
        """Register a new holiday dynamically."""
        self._holidays.add(holiday_date)

    def remove_holiday(self, holiday_date: datetime.date) -> None:
        """Remove a holiday date if needed for backtesting or testing."""
        self._holidays.discard(holiday_date)

    def is_holiday(self, dt: datetime.date) -> bool:
        """Check if a date is a registered PSX holiday.

        Args:
            dt: Calendar date.

        Returns:
            True if date is a fixed national or declared Islamic/PSX holiday.
        """
        if self.table.is_fixed(dt):
            return True
        return dt in self._holidays

    def is_trading_day(self, dt: datetime.date) -> bool:
        """Check if the given date is an active PSX trading day.

        Active trading days are Monday to Friday excluding official holidays.

        Args:
            dt: Calendar date.

        Returns:
            True if PSX is open for trading on this date.
        """
        # Saturday = 5, Sunday = 6
        if dt.weekday() >= 5:
            return False
        return not self.is_holiday(dt)

    def next_trading_day(self, dt: datetime.date) -> datetime.date:
        """Find the earliest trading day strictly after the given date.

        Args:
            dt: Reference date.

        Returns:
            Next active trading day.
        """
        current = dt + datetime.timedelta(days=1)
        while not self.is_trading_day(current):
            current += datetime.timedelta(days=1)
        return current

    def previous_trading_day(self, dt: datetime.date) -> datetime.date:
        """Find the latest trading day strictly before the given date.

        Args:
            dt: Reference date.

        Returns:
            Previous active trading day.
        """
        current = dt - datetime.timedelta(days=1)
        while not self.is_trading_day(current):
            current -= datetime.timedelta(days=1)
        return current

    def get_trading_days_between(
        self, start_date: datetime.date, end_date: datetime.date
    ) -> list[datetime.date]:
        """Get list of active trading days within a closed interval [start_date, end_date]."""
        days: list[datetime.date] = []
        cur = start_date
        while cur <= end_date:
            if self.is_trading_day(cur):
                days.append(cur)
            cur += datetime.timedelta(days=1)
        return days

    def open_time(self, dt: datetime.date) -> datetime.datetime:
        """When the session of the given date opens, in Pakistan time."""
        start = FRIDAY_S1_OPEN if dt.weekday() == 4 else REGULAR_OPEN
        return datetime.datetime.combine(dt, start, tzinfo=self.tz)

    def close_time(self, dt: datetime.date) -> datetime.datetime:
        """When the session of the given date closes, in Pakistan time."""
        end = FRIDAY_S2_CLOSE if dt.weekday() == 4 else REGULAR_CLOSE
        return datetime.datetime.combine(dt, end, tzinfo=self.tz)

    def get_sessions_for_date(self, dt: datetime.date) -> list[dict[str, Any]]:
        """Retrieve operational trading session windows for a given date.

        Args:
            dt: Calendar date.

        Returns:
            List of session descriptions with 'session_type', 'open', and 'close' times.
        """
        if not self.is_trading_day(dt):
            return []

        # Friday split session
        if dt.weekday() == 4:
            return [
                {
                    "session_type": "FRIDAY_SESSION_1",
                    "open": FRIDAY_S1_OPEN,
                    "close": FRIDAY_S1_CLOSE,
                },
                {
                    "session_type": "FRIDAY_SESSION_2",
                    "open": FRIDAY_S2_OPEN,
                    "close": FRIDAY_S2_CLOSE,
                },
            ]

        # Mon - Thu regular session
        return [
            {
                "session_type": "REGULAR",
                "open": REGULAR_OPEN,
                "close": REGULAR_CLOSE,
            }
        ]
