"""Index history from SCS Trade, past KMI-30 lists, and tests that use them."""

import datetime as dt
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import pandas as pd
import pytest
import respx

from psx_predictor.backtesting.strategies import run_strategy
from psx_predictor.backtesting.swing import run_swing_backtest
from psx_predictor.backtesting.universe import load_test_universe
from psx_predictor.collectors.kmi30_members import (
    IndexFileError,
    KMI30Members,
    parse_index_sheet,
)
from psx_predictor.macro.index_collector import SCSIndexCollector, clean_index_rows
from psx_predictor.macro.schemas import MacroDataPoint, MacroIndicatorType
from psx_predictor.macro.storage import MacroStorage
from psx_predictor.monitoring.reference_data import reference_data_warnings
from psx_predictor.news.calendar import PKT_TZ, PSXMarketCalendar
from psx_predictor.storage.paths import ensure_directories


def _row(day: str, close: float) -> dict[str, object]:
    midnight = dt.datetime.combine(dt.date.fromisoformat(day), dt.time(), tzinfo=PKT_TZ)
    return {
        "kse_index_date": f"/Date({int(midnight.timestamp() * 1000)})/",
        "kse_index_close": close,
    }


# ------------------------------------------------------------------ index history


def test_misdated_index_rows_are_dropped() -> None:
    rows = [
        _row("2024-06-10", 121006.57),
        _row("2024-06-05", 123100.0),
        _row("2024-06-06", 121006.57),  # belongs to 10 June
        _row("2024-06-06", 122478.74),
        _row("2024-06-07", 122100.0),
        _row("2024-06-07", 122100.0),  # exact duplicate
        _row("2024-06-09", 99999.0),  # a Sunday
        {"kse_index_date": None, "kse_index_close": 5},
    ]
    closes = clean_index_rows(rows)
    assert list(closes) == [dt.date(2024, 6, d) for d in (5, 6, 7, 10)]
    assert closes[dt.date(2024, 6, 6)] == 122478.74


def test_todays_index_counts_only_after_the_close(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_row("2026-12-22", 100.0), _row("2026-12-23", 101.0)]
    collector = SCSIndexCollector()
    span = (dt.date(2026, 12, 1), dt.date(2026, 12, 23))

    def at(hour: int) -> None:
        now = dt.datetime(2026, 12, 23, hour, 0, tzinfo=PKT_TZ)
        monkeypatch.setattr(collector, "_now", lambda: now)

    with respx.mock() as router:
        route = router.post(SCSIndexCollector.ENDPOINT_URL).mock(
            return_value=httpx.Response(200, json={"d": rows})
        )
        at(12)
        assert list(collector.fetch("KSE 100", *span)) == [dt.date(2026, 12, 22)]
        at(17)
        assert len(collector.fetch("KSE 100", *span)) == 2
        assert b'"par":"KSE 100"' in route.calls[0].request.content.replace(b": ", b":")
        route.mock(return_value=httpx.Response(500))
        assert collector.fetch("KSE 100", *span) == {}


def _index_points(indicator: MacroIndicatorType, n: int) -> list[MacroDataPoint]:
    return [
        MacroDataPoint(
            indicator=indicator.value,
            observation_date=d.date().isoformat(),
            public_release_date=d.date().isoformat(),
            value=1000.0 + i,
        )
        for i, d in enumerate(pd.bdate_range("2021-11-01", periods=n))
    ]


def test_index_history_is_asked_for_once(tmp_path: Path) -> None:
    storage = MacroStorage(storage_paths=ensure_directories(tmp_path))
    assert storage._index_start() is None
    storage.persist_raw(_index_points(MacroIndicatorType.KSE_100, 1100))
    assert storage._index_start() is None  # KMI-30 still missing
    storage.persist_raw(_index_points(MacroIndicatorType.KMI_30, 1100))
    newest = storage.index_closes(MacroIndicatorType.KMI_30).index[-1]
    assert storage._index_start() == newest - dt.timedelta(days=10)


def test_days_before_the_first_reading_stay_empty(tmp_path: Path) -> None:
    storage = MacroStorage(storage_paths=ensure_directories(tmp_path))
    raw = pd.DataFrame(
        [p.to_dict() for p in _index_points(MacroIndicatorType.KSE_100, 3)]
    )
    days = [dt.date(2021, 10, 29), dt.date(2021, 11, 1), dt.date(2021, 11, 8)]
    daily = storage.build_daily_features(raw, days)
    assert np.isnan(daily["kse100_index"].iloc[0])
    assert daily["kse100_index"].tolist()[1:] == [1000.0, 1002.0]


def test_market_traded_on_9_november_2021_only() -> None:
    calendar = PSXMarketCalendar()
    assert calendar.is_trading_day(dt.date(2021, 11, 9))
    assert not calendar.is_trading_day(dt.date(2022, 11, 9))


# ------------------------------------------------------------------ KMI-30 lists

OLD = [f"OLD{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + ["AAA", "BBB", "CCC", "DDD"]
NEW = [*OLD[:-1], "NEWCO"]
SWITCH = dt.date(2026, 6, 17)


def _sheet(symbols: list[str]) -> pd.DataFrame:
    rows = [["ISIN", "SYMBOL", "COMPANY", "PRICE", "IDX WT %"]]
    rows += [[f"PK{i}", s, f"{s} Limited", 10.0, 100 / 30] for i, s in enumerate(symbols)]
    return pd.DataFrame(rows)


def _saved(paths: dict[str, Path], lists: dict[dt.date, list[str]]) -> KMI30Members:
    members = KMI30Members(paths)
    for day, symbols in lists.items():
        members._save(parse_index_sheet(_sheet(symbols)).assign(date=day))
    return members


def test_index_sheet_is_read_by_its_column_names() -> None:
    sheet = _sheet(["OGDCXD", "MARI", "SYS"])
    sheet.loc[len(sheet)] = [None, "TOTAL", None, None, None]
    rows = parse_index_sheet(sheet)
    assert rows["symbol"].tolist() == ["OGDC", "MARI", "SYS"]  # ex-dividend mark removed
    assert rows["company"].iloc[1] == "MARI Limited"
    with pytest.raises(IndexFileError):
        parse_index_sheet(pd.DataFrame([["nothing", "here"]]))


def test_the_day_of_a_change_is_found_with_few_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = KMI30Members(ensure_directories(tmp_path))
    monkeypatch.setattr(members, "PAUSE", 0.0)
    asked: list[dt.date] = []

    def fetch(day: dt.date) -> Optional[pd.DataFrame]:
        asked.append(day)
        if day == dt.date(2026, 6, 15):
            return None  # PSX has no file for this session
        return parse_index_sheet(_sheet(NEW if day >= SWITCH else OLD)).assign(date=day)

    monkeypatch.setattr(members, "fetch_day", fetch)
    res = members.update(since=dt.date(2026, 1, 5), until=dt.date(2026, 11, 30))
    changes = members.changes()
    assert len(changes) == 1 and changes[0].day == SWITCH
    assert changes[0].added == ("NEWCO",) and changes[0].removed == ("DDD",)
    assert res.fetched == len(set(asked)) - res.no_file <= 15

    # Nothing left to ask for.
    before = len(asked)
    members.update(since=dt.date(2026, 1, 5), until=dt.date(2026, 11, 30))
    assert len(asked) == before

    mask = members.member_mask("NEWCO", [dt.date(2026, 6, 16), SWITCH, dt.date(2027, 1, 4)])
    assert mask is not None and mask.tolist() == [False, True, True]


def test_download_stops_after_two_failures_in_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = KMI30Members(ensure_directories(tmp_path))
    monkeypatch.setattr(members, "PAUSE", 0.0)
    monkeypatch.setattr(members, "BACKOFF", 0.0)
    calls: list[dt.date] = []

    def fail(day: dt.date) -> None:
        calls.append(day)
        raise IndexFileError("down")

    monkeypatch.setattr(members, "fetch_day", fail)
    res = members.update(since=dt.date(2026, 1, 5), until=dt.date(2026, 11, 30))
    assert len(calls) == 2 and len(res.errors) == 2


def test_missing_file_and_error_page_are_told_apart(tmp_path: Path) -> None:
    members = KMI30Members(ensure_directories(tmp_path))
    url = "https://dps.psx.com.pk/download/indhist/2026-12-22.xls"
    with respx.mock() as router:
        router.get(url).mock(return_value=httpx.Response(404))
        assert members.fetch_day(dt.date(2026, 12, 22)) is None
        router.get(url).mock(return_value=httpx.Response(200, text="<html>busy</html>"))
        with pytest.raises(IndexFileError):
            members.fetch_day(dt.date(2026, 12, 22))


def test_pipeline_page_warns_when_the_list_changed(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    today = dt.date(2026, 12, 23)
    assert reference_data_warnings(today, storage_paths=paths) == []
    _saved(paths, {dt.date(2026, 6, 1): OLD, SWITCH: NEW})
    warnings = reference_data_warnings(today, storage_paths=paths)
    assert len(warnings) == 1 and "17 June 2026" in warnings[0] and "NEWCO" in warnings[0]


# ------------------------------------------------------- tests on the right stocks


def _prices(symbol: str, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.015, n)))
    days = pd.bdate_range("2024-08-01", periods=n).date
    return pd.DataFrame(
        {
            "symbol": symbol,
            "trade_date": days,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adjusted_close": close,
            "volume": 1e6,
            "split_ratio": 1.0,
            "dividend_amount": 0.0,
        }
    )


def test_universe_tests_cover_past_members_only_while_inside(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    today_only = load_test_universe(paths, ["AAA"], _prices)
    assert list(today_only.prices) == ["AAA"] and not today_only.point_in_time
    assert "today's KMI-30" in today_only.note

    left = dt.date(2026, 2, 2)
    _saved(paths, {dt.date(2024, 8, 1): OLD, left: NEW})
    universe = load_test_universe(
        paths, ["NEWCO"], lambda s: pd.DataFrame() if s == "OLDA" else _prices(s)
    )
    assert "DDD" in universe.prices and universe.without_prices == ["OLDA"]
    assert "OLDA" in universe.note

    in_index = universe.membership["DDD"]
    run = run_strategy(_prices("DDD"), "macd", "DDD", in_index=in_index)
    hold = run.benchmark.equity_curve
    gone = pd.to_datetime(hold["trade_date"]).dt.date >= left
    assert (hold.loc[~gone, "shares"] > 0).all() and (hold.loc[gone, "shares"] == 0).all()
    assert (run.simulation.equity_curve.loc[gone, "shares"] == 0).all()

    swing = run_swing_backtest(_prices("DDD"), "DDD", in_index=in_index)
    assert all(t.entry_date < left for t in swing.trades)
    bench = swing.benchmark.equity_curve
    assert bench["shares"].iloc[-1] == 0
