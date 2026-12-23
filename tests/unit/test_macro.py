"""Unit tests for Phase 14: Macroeconomic Data Ingestion & Temporal Alignment."""

import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.macro.index_collector import SCSIndexCollector
from psx_predictor.macro.market_collector import MarketMacroCollector
from psx_predictor.macro.sbp_collector import SBPMacroCollector
from psx_predictor.macro.schemas import MacroDataPoint, MacroIndicatorType
from psx_predictor.macro.storage import MacroStorage
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.storage.parquet_io import read_parquet


@pytest.fixture
def temp_macro_storage(tmp_path: Path) -> MacroStorage:
    """Fixture providing an isolated MacroStorage instance with temporary directories."""
    raw_macro = tmp_path / "raw" / "macro"
    raw_macro.mkdir(parents=True, exist_ok=True)
    proc_macro = tmp_path / "processed" / "macro"
    proc_macro.mkdir(parents=True, exist_ok=True)

    storage_paths = {
        "root": tmp_path,
        "raw_macro": raw_macro,
        "processed_macro": proc_macro,
    }
    return MacroStorage(calendar=PSXMarketCalendar(), storage_paths=storage_paths)


# --- SBP and Market Collector Tests ---


def test_sbp_collector_rates() -> None:
    """Verify SBP policy rates and KIBOR data points have proper dates and units."""
    collector = SBPMacroCollector()
    rates = collector.fetch_policy_rates()
    kibor = collector.fetch_kibor_rates()
    cpi = collector.fetch_cpi_inflation()

    assert len(rates) >= 11
    assert len(kibor) == len(rates)
    assert len(cpi) >= 30

    first_rate = rates[0]
    assert first_rate.unit == "PERCENT"
    assert first_rate.indicator == MacroIndicatorType.SBP_POLICY_RATE.value
    assert first_rate.value > 0

    first_kibor = kibor[0]
    assert first_kibor.indicator == MacroIndicatorType.KIBOR_6M.value
    assert first_kibor.value > first_rate.value  # KIBOR maintains spread over policy rate


@pytest.fixture(autouse=True)
def _no_index_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCS Trade has no index closes (tests/unit/test_index_data.py covers that source)."""
    monkeypatch.setattr(SCSIndexCollector, "fetch", lambda self, name, start, end: {})


def _offline_market(monkeypatch: pytest.MonkeyPatch) -> None:
    """Yahoo and PSX return nothing, so the collectors use their offline path."""
    import yfinance

    class _NoData:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def history(self, **_: Any) -> pd.DataFrame:
            return pd.DataFrame()

    monkeypatch.setattr(yfinance, "Ticker", _NoData)
    monkeypatch.setattr(MarketMacroCollector, "_kse100_from_dps_home", lambda self, s, e: [])


def test_market_collector_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MarketMacroCollector returns USD/PKR, Brent crude, and KSE-100."""
    _offline_market(monkeypatch)
    collector = MarketMacroCollector(fallback_on_error=True)
    start = datetime.date(2026, 1, 1)
    end = datetime.date(2026, 1, 15)

    usd_points = collector.fetch_usd_pkr(start, end)
    brent_points = collector.fetch_brent_crude(start, end)
    kse_points = collector.fetch_kse100(start, end)

    assert len(usd_points) > 0
    assert len(brent_points) > 0
    assert len(kse_points) > 0

    assert usd_points[0].indicator == MacroIndicatorType.USD_PKR.value
    assert usd_points[0].unit == "PKR"
    assert brent_points[0].indicator == MacroIndicatorType.BRENT_CRUDE.value
    assert brent_points[0].unit == "USD_PER_BBL"
    assert kse_points[0].indicator == MacroIndicatorType.KSE_100.value
    assert kse_points[0].unit == "POINTS"


# --- Look-Ahead Bias Prevention & Forward-Fill Tests ---


def test_macro_forward_fill_only_after_release(temp_macro_storage: MacroStorage) -> None:
    """Verify that forward-fill begins strictly at public_release_date, not observation_date.

    Scenario:
    - December 2023 CPI (obs: 2023-12-31, release: 2024-01-01, value: 29.7)
    - January 2024 CPI (obs: 2024-01-31, release: 2024-02-01, value: 28.3)

    Strict Temporal Invariant:
    - On 2024-01-15, January CPI is NOT yet known. The latest available CPI MUST be 29.7!
    - On 2024-02-01, January CPI becomes public. The available CPI updates to 28.3!
    """
    raw_data = [
        MacroDataPoint(
            indicator=MacroIndicatorType.CPI_YOY.value,
            observation_date="2023-12-31",
            public_release_date="2024-01-01",
            value=29.7,
            unit="PERCENT",
        ),
        MacroDataPoint(
            indicator=MacroIndicatorType.CPI_YOY.value,
            observation_date="2024-01-31",
            public_release_date="2024-02-01",
            value=28.3,
            unit="PERCENT",
        ),
        # Seed placeholder USD/PKR so full vector builds cleanly
        MacroDataPoint(
            indicator=MacroIndicatorType.USD_PKR.value,
            observation_date="2024-01-01",
            public_release_date="2024-01-01",
            value=281.50,
            unit="PKR",
        ),
    ]
    raw_df = pd.DataFrame([p.to_dict() for p in raw_data])

    trading_dates = [
        datetime.date(2024, 1, 15),
        datetime.date(2024, 1, 31),
        datetime.date(2024, 2, 1),
        datetime.date(2024, 2, 2),
    ]

    features = temp_macro_storage.build_daily_features(raw_df=raw_df, trading_dates=trading_dates)

    val_jan15 = features[features["session_date"] == "2024-01-15"]["cpi_yoy"].iloc[0]
    val_jan31 = features[features["session_date"] == "2024-01-31"]["cpi_yoy"].iloc[0]
    val_feb01 = features[features["session_date"] == "2024-02-01"]["cpi_yoy"].iloc[0]
    val_feb02 = features[features["session_date"] == "2024-02-02"]["cpi_yoy"].iloc[0]

    # January 15 and January 31 MUST NOT see January's 28.3% inflation rate!
    assert val_jan15 == 29.7
    assert val_jan31 == 29.7

    # February 1 and February 2 can legitimately see the newly released 28.3% rate!
    assert val_feb01 == 28.3
    assert val_feb02 == 28.3


def test_oil_price_merging(temp_macro_storage: MacroStorage) -> None:
    """Verify Brent crude joins on contemporaneous trade dates with correct 1-day returns."""
    raw_data = [
        MacroDataPoint(
            indicator=MacroIndicatorType.BRENT_CRUDE.value,
            observation_date="2026-09-08",
            public_release_date="2026-09-08",
            value=80.00,
            unit="USD_PER_BBL",
        ),
        MacroDataPoint(
            indicator=MacroIndicatorType.BRENT_CRUDE.value,
            observation_date="2026-09-09",
            public_release_date="2026-09-09",
            value=82.00,
            unit="USD_PER_BBL",
        ),
        MacroDataPoint(
            indicator=MacroIndicatorType.BRENT_CRUDE.value,
            observation_date="2026-09-10",
            public_release_date="2026-09-10",
            value=77.90,
            unit="USD_PER_BBL",
        ),
    ]
    raw_df = pd.DataFrame([p.to_dict() for p in raw_data])

    trading_dates = [
        datetime.date(2026, 9, 8),
        datetime.date(2026, 9, 9),
        datetime.date(2026, 9, 10),
    ]

    features = temp_macro_storage.build_daily_features(raw_df=raw_df, trading_dates=trading_dates)

    assert len(features) == 3
    assert features.iloc[0]["brent_crude"] == 80.00
    assert features.iloc[1]["brent_crude"] == 82.00
    assert features.iloc[2]["brent_crude"] == 77.90

    # 1-day return: on Sep 9: (82 - 80) / 80 = +0.025 (+2.5%)
    # on Sep 10: (77.9 - 82) / 82 = -0.05 (-5.0%)
    ret_sep9 = features.iloc[1]["brent_return_1d"]
    ret_sep10 = features.iloc[2]["brent_return_1d"]

    assert abs(ret_sep9 - 0.025) < 1e-4
    assert abs(ret_sep10 - (-0.05)) < 1e-4


# --- CLI Integration Tests ---


def test_cli_macro_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify psx macro update and psx macro status execute cleanly via CliRunner."""
    from psx_predictor.storage.paths import ensure_directories

    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path))
    _offline_market(monkeypatch)
    paths = ensure_directories(tmp_path)

    runner = CliRunner()

    # 1. Test update command
    res_update = runner.invoke(app, ["macro", "update"])
    assert res_update.exit_code == 0
    assert "Macroeconomic Data Ingestion Summary" in res_update.stdout
    assert "Raw Data Points Collected" in res_update.stdout
    assert "SUCCESS: Macro update completed with zero lookahead bias!" in res_update.stdout

    # Verify Parquet files exist
    raw_file = paths["raw_macro"] / "macro_raw.parquet"
    proc_file = paths["processed_macro"] / "macro_daily.parquet"
    assert raw_file.exists()
    assert proc_file.exists()

    df_raw = read_parquet(raw_file)
    assert not df_raw.empty
    df_proc = read_parquet(proc_file)
    assert not df_proc.empty
    assert "usd_pkr" in df_proc.columns
    assert "sbp_policy_rate" in df_proc.columns
    assert "brent_crude" in df_proc.columns

    # 2. Test status command
    res_status = runner.invoke(app, ["macro", "status"])
    assert res_status.exit_code == 0
    assert "Macroeconomic Storage" in res_status.stdout
    assert "Raw Macro" in res_status.stdout
    assert "Daily Macro" in res_status.stdout


# ---------------------------------------------------------------------------
# USD/PKR: Yahoo interleaves two price levels; keep the one the reference rate confirms
# ---------------------------------------------------------------------------
def _fx(day: str, value: float):
    from psx_predictor.macro.schemas import MacroDataPoint

    return MacroDataPoint(
        indicator="USD_PKR",
        observation_date=day,
        public_release_date=day,
        value=value,
        unit="PKR",
        frequency="DAILY",
        source="Yahoo Finance (PKR=X)",
    )


def test_clean_fx_levels_drops_quotes_on_the_wrong_level() -> None:
    from psx_predictor.macro.market_collector import clean_fx_levels

    # Real Yahoo values from Nov 2026: the ~267-268 quotes are the glitch.
    raw = [
        ("2026-11-13", 276.30), ("2026-11-16", 268.47), ("2026-11-17", 267.56),
        ("2026-11-18", 267.67), ("2026-11-19", 267.69), ("2026-11-20", 276.20),
        ("2026-11-23", 267.12), ("2026-11-24", 276.35),
    ]
    kept = clean_fx_levels([_fx(d, v) for d, v in raw], anchor=276.55)
    assert [p.observation_date for p in kept] == ["2026-11-13", "2026-11-20", "2026-11-24"]
    assert all(abs(p.value - 276.3) < 0.2 for p in kept)


def test_clean_fx_levels_keeps_a_real_lasting_move() -> None:
    from psx_predictor.macro.market_collector import clean_fx_levels

    # A devaluation from 230 to 262 that lasts is real, not a glitch.
    days = [f"2023-01-{d:02d}" for d in range(2, 22)]
    values = [230.0] * 10 + [262.0] * 10
    kept = clean_fx_levels([_fx(d, v) for d, v in zip(days, values, strict=True)], anchor=262.5)
    assert len(kept) == 20


def test_clean_fx_levels_without_anchor_changes_nothing() -> None:
    from psx_predictor.macro.market_collector import clean_fx_levels

    pts = [_fx("2026-11-23", 267.12), _fx("2026-11-24", 276.35)]
    assert clean_fx_levels(pts, anchor=None) == pts
