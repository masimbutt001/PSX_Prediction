"""Warnings when the hand-kept tables (SBP rate, inflation, holidays, Shariah) are out of date.

These tables are typed in by hand, so nothing fails when they go stale: the numbers just
stop being true. The checks here compare them with the dates on which new figures are due.
"""

import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

from psx_predictor.collectors.kmi30_members import KMI30Members
from psx_predictor.companies.shariah import SHARIAH_FILENAME, load_shariah
from psx_predictor.config.loader import find_default_config_dir, load_config
from psx_predictor.macro.sbp_collector import MACRO_RATES_FILENAME
from psx_predictor.news.calendar import (
    HOLIDAYS_FILENAME,
    PKT_TZ,
    holiday_list_warning,
    load_holidays,
)

# PBS publishes last month's CPI on the first working day or two of the month.
CPI_DUE_DAY = 5


def _month_before(day: datetime.date) -> datetime.date:
    """Last day of the month before the given date."""
    return day.replace(day=1) - datetime.timedelta(days=1)


def macro_rate_warnings(today: datetime.date, rates_file: Optional[Path] = None) -> list[str]:
    """Warnings about the SBP policy rate and CPI table."""
    path = rates_file or (find_default_config_dir() / MACRO_RATES_FILENAME)
    if not path.exists():
        return [f"config/{MACRO_RATES_FILENAME} is missing, so there is no SBP or CPI data."]
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    warnings: list[str] = []
    checked = str(raw.get("policy_rate_checked_on") or "")
    meetings = sorted(str(d) for d in raw.get("sbp_meeting_dates") or [])
    # A meeting announces after the close, so it only needs a look from the next day on.
    unchecked = [d for d in meetings if checked < d < today.isoformat()]
    if unchecked:
        warnings.append(
            f"SBP met on {unchecked[-1]} and the policy rate has not been checked since. "
            f"Update config/{MACRO_RATES_FILENAME}."
        )
    elif meetings and meetings[-1] < today.isoformat():
        warnings.append(
            f"The SBP meeting dates end on {meetings[-1]}. Add the new calendar to "
            f"config/{MACRO_RATES_FILENAME}."
        )

    releases = [str(r["observation_date"]) for r in raw.get("cpi_releases") or []]
    newest = max(releases) if releases else ""
    due = _month_before(today)
    if today.day < CPI_DUE_DAY:
        due = _month_before(due)
    if newest < due.isoformat():
        warnings.append(
            f"Inflation for {due.strftime('%B %Y')} is not entered yet. "
            f"Update config/{MACRO_RATES_FILENAME}."
        )
    return warnings


def reference_data_warnings(
    today: Optional[datetime.date] = None,
    config_dir: Optional[Path] = None,
    storage_paths: Optional[dict[str, Path]] = None,
) -> list[str]:
    """Every warning about hand-kept tables, in plain words; empty when all are current.

    With ``storage_paths`` the followed stocks are also compared with the newest saved
    KMI-30 list.
    """
    day = today or datetime.datetime.now(PKT_TZ).date()
    folder = config_dir or find_default_config_dir()
    warnings = macro_rate_warnings(day, folder / MACRO_RATES_FILENAME)
    holiday = holiday_list_warning(day, load_holidays(folder / HOLIDAYS_FILENAME))
    if holiday:
        warnings.append(holiday)
    screen = load_shariah(folder / SHARIAH_FILENAME).warning(day)
    if screen:
        warnings.append(screen)
    if storage_paths is not None:
        followed = [s.symbol for s in load_config(folder).get_enabled_stocks()]
        members = KMI30Members(storage_paths).universe_warning(followed)
        if members:
            warnings.append(members)
    return warnings
