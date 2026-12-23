"""Tests for the hand-kept tables: SBP rate, inflation, PSX holidays, and their warnings."""

import datetime
from pathlib import Path

import pandas as pd
import pytest

from psx_predictor.config.loader import find_default_config_dir
from psx_predictor.macro.sbp_collector import SBPMacroCollector, load_macro_rates
from psx_predictor.macro.schemas import MacroDataPoint
from psx_predictor.macro.storage import MacroStorage
from psx_predictor.monitoring.reference_data import macro_rate_warnings, reference_data_warnings
from psx_predictor.news.calendar import PSXMarketCalendar, holiday_list_warning, load_holidays
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

D = datetime.date


def test_policy_rate_table_matches_sbp() -> None:
    rates, cpi, _ = load_macro_rates()
    by_release = {rel: rate for _, rel, rate in rates}
    assert by_release["2024-12-17"] == 13.0
    assert by_release["2025-05-06"] == 11.0
    assert by_release["2026-10-27"] == 12.0
    cpi_by_month = {obs[:7]: yoy for obs, _, yoy, _ in cpi}
    assert cpi_by_month["2025-04"] == 0.3
    assert cpi_by_month["2026-09"] == 10.3
    assert cpi_by_month["2026-11"] == 9.7


def test_tables_are_in_order_and_have_no_missing_month() -> None:
    rates, cpi, _ = load_macro_rates()
    assert [r[1] for r in rates] == sorted({r[1] for r in rates})
    assert all(obs <= rel for obs, rel, _ in rates)
    months = pd.PeriodIndex([c[0] for c in cpi], freq="M")
    assert list(months) == list(pd.period_range(months[0], months[-1], freq="M"))
    assert all(obs < rel for obs, rel, _, _ in cpi)


def test_corrected_table_replaces_saved_wrong_rows(tmp_path: Path) -> None:
    """A rate that was removed from the YAML must also leave the saved macro file."""
    storage = MacroStorage(storage_paths=ensure_directories(tmp_path / "data"))

    def point(indicator: str, day: str, value: float) -> dict:
        return MacroDataPoint(
            indicator=indicator,
            observation_date=day,
            public_release_date=day,
            value=value,
            unit="X",
            frequency="EVENT",
            source="old",
        ).to_dict()

    old = [
        point("SBP_POLICY_RATE", "2026-07-13", 8.5),
        point("BRENT_CRUDE", "2026-07-13", 70.0),
    ]
    write_parquet_atomic(pd.DataFrame(old), storage.raw_file)

    storage.persist_raw(SBPMacroCollector().fetch_all())

    raw = read_parquet(storage.raw_file)
    assert not ((raw["indicator"] == "SBP_POLICY_RATE") & (raw["value"] == 8.5)).any()
    assert (raw["indicator"] == "BRENT_CRUDE").sum() == 1


@pytest.mark.parametrize(
    "day",
    [D(2024, 2, 8), D(2024, 5, 28), D(2024, 9, 17), D(2025, 3, 28), D(2025, 6, 9), D(2026, 8, 26)],
)
def test_closed_days_that_were_missing(day: datetime.date) -> None:
    assert not PSXMarketCalendar().is_trading_day(day)


@pytest.mark.parametrize("day", [D(2024, 9, 16), D(2025, 9, 5), D(2026, 5, 29), D(2026, 8, 25)])
def test_trading_days_that_were_marked_closed(day: datetime.date) -> None:
    assert PSXMarketCalendar().is_trading_day(day)


def test_holiday_list_warning_only_after_psx_publishes() -> None:
    assert holiday_list_warning(D(2026, 12, 23)) is None
    table = load_holidays()
    year = max(table.years_with_list()) + 1
    assert holiday_list_warning(D(year, 1, 10)) is None
    assert str(year) in (holiday_list_warning(D(year, 1, 25)) or "")


def test_missing_holiday_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_holidays(tmp_path / "market_holidays.yaml")


def _rates_file(tmp_path: Path, checked: str = "2026-12-23", last_cpi: str = "2026-11-30") -> Path:
    path = tmp_path / "macro_rates.yaml"
    path.write_text(
        f'policy_rate_checked_on: "{checked}"\n'
        'sbp_meeting_dates: ["2026-12-14", "2027-01-25", "2027-03-08"]\n'
        "cpi_releases:\n"
        f'  - {{observation_date: "{last_cpi}", release_date: "2026-12-01", '
        "yoy_pct: 9.7, mom_pct: 0.5}\n",
        encoding="utf-8",
    )
    return path


def test_no_warning_when_current(tmp_path: Path) -> None:
    path = _rates_file(tmp_path)
    assert macro_rate_warnings(D(2026, 12, 24), path) == []
    assert macro_rate_warnings(D(2027, 1, 2), path) == []  # December CPI is not out yet


def test_warns_after_sbp_meeting_and_missing_cpi(tmp_path: Path) -> None:
    path = _rates_file(tmp_path)
    assert not any("SBP" in w for w in macro_rate_warnings(D(2027, 1, 25), path))
    late = macro_rate_warnings(D(2027, 1, 26), path)
    assert any("2027-01-25" in w for w in late)
    assert any("December 2026" in w for w in late)
    checked = _rates_file(tmp_path, checked="2027-01-26", last_cpi="2026-12-31")
    assert macro_rate_warnings(D(2027, 1, 26), checked) == []


def test_warns_when_meeting_calendar_runs_out(tmp_path: Path) -> None:
    path = _rates_file(tmp_path, checked="2027-03-09", last_cpi="2027-02-28")
    assert any("end on 2027-03-08" in w for w in macro_rate_warnings(D(2027, 3, 10), path))


def test_repository_tables_are_current_on_the_day_they_were_checked() -> None:
    assert reference_data_warnings(D(2026, 12, 24), find_default_config_dir()) == []
