"""The user's own shares: checks on what was typed in, value, dividends and risk."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psx_predictor.portfolio import holdings as own
from psx_predictor.scheduler.runner import DailyPipelineRunner
from psx_predictor.storage.paths import ensure_directories

TODAY = dt.date(2026, 12, 24)


def _entered(**columns: list[object]) -> pd.DataFrame:
    return pd.DataFrame(columns)


def _prices(rows: list[tuple[str, float]], **more: list[float]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["trade_date", "close"])
    for col in ("open", "high", "low"):
        df[col] = df["close"]
    df["volume"] = 1000
    return df.assign(**more)


def test_rows_that_cannot_be_used_are_explained() -> None:
    rows, problems = own.clean_holdings(
        _entered(
            symbol=["ffc", "XYZ", "OGDC", "OGDC", None, "MEBL"],
            shares=[100, 5, 2.5, 10, None, 7],
            buy_price=[400, 1, 1, None, None, 500],
            buy_date=["2026-01-05", None, None, None, None, "2027-01-01"],
        ),
        {"FFC", "OGDC", "MEBL"},
        today=TODAY,
    )
    assert rows.to_dict("records") == [
        {
            "symbol": "FFC",
            "shares": 100,
            "buy_price": 400.0,
            "buy_date": "2026-01-05",
            "saved_on": "2026-12-24",
        }
    ]
    assert len(problems) == 4
    assert problems[0].startswith("XYZ") and "whole number" in problems[1]


def test_saving_keeps_the_version_before_and_the_first_saved_day(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    first, _ = own.clean_holdings(
        _entered(symbol=["FFC"], shares=[100], buy_price=[400.0], buy_date=[None]),
        {"FFC"},
        today=dt.date(2026, 11, 1),
    )
    own.save_holdings(paths, first)
    loaded = own.load_holdings(paths)
    again, _ = own.clean_holdings(
        pd.concat([loaded, loaded.assign(shares=50)]), {"FFC"}, today=TODAY, before=loaded
    )
    own.save_holdings(paths, again)
    assert own.load_holdings(paths)["saved_on"].tolist() == ["2026-11-01", "2026-12-24"]
    assert own.held_symbols(paths) == ["FFC"]
    assert (tmp_path / "portfolio" / "holdings_previous.csv").exists()


def test_value_profit_and_dividends() -> None:
    prices = {
        "FFC": _prices(
            [("2026-12-01", 100.0), ("2026-12-02", 100.0), ("2026-12-03", 98.0)],
            dividend_amount=[0.0, 4.0, 0.0],
        ),
        # Two for one on the last day: the holder now has twice the shares.
        "SYS": _prices(
            [("2026-12-01", 200.0), ("2026-12-02", 200.0), ("2026-12-03", 101.0)],
            dividend_amount=[0.0, 6.0, 0.0],
            split_ratio=[1.0, 1.0, 2.0],
        ),
    }
    rows, problems = own.clean_holdings(
        _entered(
            symbol=["FFC", "FFC", "SYS"],
            shares=[10, 30, 20],
            buy_price=[90.0, 110.0, 95.0],
            buy_date=["2026-12-01", "2026-12-02", "2026-12-01"],
        ),
        {"FFC", "SYS"},
        today=dt.date(2026, 12, 1) + dt.timedelta(days=1),
    )
    assert not problems
    folio = own.value_holdings(rows, prices, {"FFC": "Fertilizer", "SYS": "Tech"}, {"FFC"})
    table = folio.positions.set_index("symbol")
    ffc, sys = table.loc["FFC"], table.loc["SYS"]
    assert (ffc["shares"], ffc["avg_price"]) == (40, 105.0)
    assert ffc["value"] == 3920 and ffc["profit"] == pytest.approx(3920 - 4200)
    assert ffc["day_change"] == pytest.approx(-80)
    # Only the 10 shares bought before the ex-date earned the dividend.
    assert ffc["dividends"] == pytest.approx(40)
    assert sys["day_change"] == pytest.approx(20 * 1.0)
    assert sys["dividends"] == pytest.approx(20 / 2 * 6)
    text = " ".join(folio.notes)
    assert "SYS: 1 share became 2" in text
    assert "SYS is not in the KMI-30" in text and "FFC is not" not in text
    assert "FFC is 66%" in text


def test_risk_uses_todays_mix() -> None:
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2025-12-01", periods=300).date
    calm = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 300))), index=days)
    wild = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 300))), index=days)
    risk = own.portfolio_risk({"A": 0.5, "B": 0.5}, {"A": calm, "B": wild})
    quiet = own.portfolio_risk({"A": 0.95, "B": 0.05}, {"A": calm, "B": wild})
    assert risk is not None and quiet is not None
    assert risk.bad_month > quiet.bad_month > 0
    assert risk.shares_of_risk["B"] > 0.9
    assert sum(risk.shares_of_risk.values()) == pytest.approx(1.0)
    assert own.portfolio_risk({"A": 1.0}, {"A": calm.head(30)}) is None


def test_daily_run_also_fetches_prices_of_owned_stocks(tmp_path: Path) -> None:
    runner = DailyPipelineRunner(data_dir=tmp_path)
    rows, _ = own.clean_holdings(
        _entered(symbol=["TREET", "FFC"], shares=[1, 1], buy_price=[1, 1], buy_date=[None, None]),
        {"TREET", "FFC"},
    )
    own.save_holdings(runner.paths, rows)
    assert runner._extra_price_symbols(["FFC"]) == ["TREET"]
