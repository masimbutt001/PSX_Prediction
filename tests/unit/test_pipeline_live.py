"""Live (non dry-run) tests for the daily EOD pipeline.

Every network call is replaced with local fake data, so these tests run offline but still
exercise the real code path of all steps: collectors, storage, features, prediction and
audit. They exist because the earlier test suite only covered dry runs, which hid broken
imports in the live steps.
"""

import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import pandas as pd
import pytest
import respx

from psx_predictor.collectors.composite import CompositeCollector
from psx_predictor.companies.events import MEETINGS_PAGE, PAGE, PAYOUTS_PAGE
from psx_predictor.flows.futures import FuturesStore
from psx_predictor.macro.index_collector import SCSIndexCollector
from psx_predictor.macro.market_collector import MarketMacroCollector
from psx_predictor.macro.sbp_collector import SBPMacroCollector
from psx_predictor.macro.storage import MacroStorage
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.news.dps_announcements import DPSAnnouncementsCollector
from psx_predictor.news.rss_collector import DEFAULT_RSS_FEEDS
from psx_predictor.predictions.predictor import LivePredictor
from psx_predictor.processing.updater import IncrementalUpdater
from psx_predictor.scheduler.jobs import DailyPipelineStep
from psx_predictor.scheduler.runner import DailyPipelineRunner
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

RUN_DATE = datetime.date(2026, 11, 20)  # A Friday and a PSX trading day
PSX_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "psx"
COMPANY_HTML = (PSX_FIXTURES / "dps_company_ENGROH.html").read_text(encoding="utf-8")
HOME_HTML = (PSX_FIXTURES / "dps_home_kse100.html").read_text(encoding="utf-8")

RSS_XML = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Markets</title>
<item><title>OGDC profit surges on new gas discovery</title>
<link>https://example.com/ogdc-profit</link>
<description>Oil and Gas Development Company reported record profit.</description>
<pubDate>Thu, 19 Nov 2026 10:00:00 +0500</pubDate><guid>ogdc-profit-1</guid></item>
</channel></rss>"""

DPS_HTML = """<table>
<tr><th>Date</th><th>Time</th><th>Symbol</th><th>Company</th><th>Title</th></tr>
<tr><td>Nov 19, 2026</td><td>11:30 AM</td><td>OGDC</td>
<td>Oil &amp; Gas Development Company Limited</td>
<td>Financial results for the quarter ended September 30, 2026</td></tr></table>"""


def _fake_prices(symbol: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
    """Deterministic OHLCV series over PSX trading days between start and end."""
    calendar = PSXMarketCalendar()
    days = [d for d in calendar.get_trading_days_between(start, end)][-400:]
    rng = np.random.default_rng(7)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0005, 0.015, len(days)))
    return pd.DataFrame(
        {
            "symbol": symbol,
            "trade_date": days,
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adjusted_close": close,
            "volume": rng.integers(100_000, 900_000, len(days)),
            "dividend_amount": 0.0,
            "split_ratio": 1.0,
            "is_upper_lock": False,
            "is_lower_lock": False,
        }
    )


class _FakeTicker:
    """Stand-in for yfinance.Ticker returning a short daily Close series."""

    def __init__(self, ticker: str) -> None:
        self.ticker = ticker

    def history(self, start: str, end: str, **_: Any) -> pd.DataFrame:
        idx = pd.bdate_range(start=start, end=end, inclusive="left")
        base = {"PKR=X": 280.0, "BZ=F": 75.0}.get(self.ticker, 120000.0)
        return pd.DataFrame({"Close": np.linspace(base, base * 1.01, len(idx))}, index=idx)


class _FailingTicker(_FakeTicker):
    def history(self, start: str, end: str, **_: Any) -> pd.DataFrame:
        raise ConnectionError("Yahoo Finance unreachable")


PAYOUT = {
    "company_code": "OGDC",
    "company_name": "Oil & Gas Dev.",
    "bm_dividend": "50%",
    "bm_bc_exp": "10 Nov 2026",
}


@pytest.fixture
def offline_network(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Replace price, macro and news network sources with local fake data."""

    def fake_fetch_historical(
        self: CompositeCollector,
        symbol: str,
        start_date: datetime.date,
        end_date: Optional[datetime.date] = None,
        save_raw_payload: bool = True,
    ) -> pd.DataFrame:
        return _fake_prices(symbol, start_date, end_date or RUN_DATE)

    monkeypatch.setattr(CompositeCollector, "fetch_historical", fake_fetch_historical)

    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", _FakeTicker)
    monkeypatch.setattr(MarketMacroCollector, "fetch_usd_pkr_reference", lambda self: 280.0)
    # The PSX market summary has no file for these days, and nothing waits between them.
    monkeypatch.setattr(FuturesStore, "fetch_day", lambda self, day: None)
    monkeypatch.setattr("psx_predictor.flows.futures.time.sleep", lambda seconds: None)

    with respx.mock(assert_all_called=False) as router:
        for url in DEFAULT_RSS_FEEDS.values():
            router.get(url).mock(return_value=httpx.Response(200, text=RSS_XML))
        router.post(DPSAnnouncementsCollector.ANNOUNCEMENTS_URL).mock(
            return_value=httpx.Response(200, text=DPS_HTML)
        )
        router.get(url__startswith=f"{DPSAnnouncementsCollector.BASE_URL}/company/").mock(
            return_value=httpx.Response(200, text=COMPANY_HTML)
        )
        router.get(MarketMacroCollector.DPS_HOME_URL).mock(
            return_value=httpx.Response(503, text="offline")
        )
        for page in (PAYOUTS_PAGE, MEETINGS_PAGE):
            router.post(f"{PAGE.format(name=page)}/chartact").mock(
                return_value=httpx.Response(200, json={"d": [PAYOUT] if "xDates" in page else []})
            )
        yield router


@pytest.fixture(autouse=True)
def _no_index_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCS Trade has no index closes (tests/unit/test_index_data.py covers that source)."""
    monkeypatch.setattr(SCSIndexCollector, "fetch", lambda self, name, start, end: {})


def test_live_pipeline_runs_every_step(tmp_path: Path, offline_network: Any) -> None:
    """Every step succeeds for real and leaves its data on disk."""
    data_dir = tmp_path / "data"
    runner = DailyPipelineRunner(data_dir=data_dir, retry_delay=0.01)

    report = runner.run_daily_pipeline(symbols=["OGDC"])

    assert report is not None
    failures = {t.step.value: t.error for t in report.tasks if t.status != "SUCCESS"}
    assert failures == {}
    assert [t.step for t in report.tasks] == list(DailyPipelineStep)

    paths = ensure_directories(data_dir)
    assert (paths["processed_prices"] / "OGDC.parquet").exists()
    assert (paths["raw_news"]).exists()
    assert (paths["processed_macro"] / "macro_daily.parquet").exists()
    assert (paths["features_technical"] / "OGDC_tech_features.parquet").exists()
    assert (data_dir / "pipeline.log").read_text(encoding="utf-8").strip()

    predictions = read_parquet(paths["predictions"] / "predictions.parquet")
    assert list(predictions["symbol"].unique()) == ["OGDC"]

    # First run ever, so the weekly training was due; one stock is too little for the shared
    # model, so the forecast came from the stock's own model and training stays due.
    assert "Not enough history for the shared model" in report.tasks[-1].message
    assert predictions["model_name"].tolist() == ["XGBoost"]
    assert runner.last_retrain_date() is None


def test_skip_non_trading_days(tmp_path: Path) -> None:
    """The scheduled run does nothing on weekends and PSX holidays."""
    runner = DailyPipelineRunner(data_dir=tmp_path / "data")
    saturday = datetime.date(2026, 11, 21)
    independence_day = datetime.date(2026, 8, 14)

    assert runner.run_daily_pipeline(skip_non_trading_days=True, run_date=saturday) is None
    assert runner.run_daily_pipeline(skip_non_trading_days=True, run_date=independence_day) is None
    assert not (tmp_path / "data" / "pipeline.log").exists()


def test_macro_update_never_invents_market_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Yahoo fails, no synthetic series is saved and the gap is reported."""
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", _FailingTicker)
    monkeypatch.setattr(MarketMacroCollector, "_kse100_from_dps_home", lambda self, s, e: [])
    storage = MacroStorage(storage_paths=ensure_directories(tmp_path / "data"))

    summary = storage.update(end_date=RUN_DATE)

    assert set(summary.missing_indicators) == {"USD_PKR", "BRENT_CRUDE", "KSE_100"}
    raw = read_parquet(storage.raw_file)
    assert not raw["source"].str.contains("Seed").any()
    daily = read_parquet(storage.processed_file)
    assert daily["usd_pkr"].isna().all()
    assert daily["sbp_policy_rate"].notna().all()


def test_market_collector_has_no_fallback_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", _FailingTicker)
    points = MarketMacroCollector().fetch_usd_pkr(RUN_DATE, RUN_DATE)
    assert points == []


def test_sbp_rates_read_from_config_file(tmp_path: Path) -> None:
    """Policy rates, CPI and the KIBOR spread come from the editable YAML file."""
    rates_file = tmp_path / "macro_rates.yaml"
    rates_file.write_text(
        "kibor_spread_over_policy: 0.5\n"
        "sbp_policy_rates:\n"
        '  - {observation_date: "2026-11-10", release_date: "2026-11-10", rate_pct: 8.0}\n'
        "cpi_releases:\n"
        '  - {observation_date: "2026-10-31", release_date: "2026-11-02", '
        "yoy_pct: 4.4, mom_pct: 0.2}\n",
        encoding="utf-8",
    )
    collector = SBPMacroCollector(rates_file=rates_file)

    assert [p.value for p in collector.fetch_policy_rates()] == [8.0]
    assert [p.value for p in collector.fetch_kibor_rates()] == [8.5]
    assert [p.value for p in collector.fetch_cpi_inflation()] == [4.4, 0.2]


def test_prediction_target_date_skips_psx_holidays(tmp_path: Path) -> None:
    predictor = LivePredictor(storage_paths=ensure_directories(tmp_path / "data"))
    # Thursday 2026-08-13 -> Friday 14 August is Independence Day -> next session Monday 17th
    assert predictor._next_business_day(datetime.date(2026, 8, 13)) == datetime.date(2026, 8, 17)


def _log_run(log_file: Path, started_at: str, success: bool, dry_run: bool = False) -> None:
    import json

    entry = {"started_at": started_at, "success": success, "dry_run": dry_run, "tasks": []}
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _catch_up_runner(tmp_path: Path) -> tuple[DailyPipelineRunner, Path]:
    log_file = tmp_path / "pipeline.log"
    return DailyPipelineRunner(data_dir=tmp_path / "data", log_path=log_file), log_file


def _pkt(y: int, m: int, d: int, hh: int, mm: int = 0) -> datetime.datetime:
    from zoneinfo import ZoneInfo

    return datetime.datetime(y, m, d, hh, mm, tzinfo=ZoneInfo("Asia/Karachi"))


def test_catch_up_decision(tmp_path: Path) -> None:
    """Catch-up runs once per session after the prices are out, retrying failures."""
    runner, log_file = _catch_up_runner(tmp_path)

    # Friday 20 Nov ran at 18:05: nothing to do on the weekend
    _log_run(log_file, "2026-11-20T13:05:00+00:00", success=True)
    assert runner.catch_up_decision(_pkt(2026, 11, 21, 18))[0] is False
    # Monday: not before 17:00
    assert runner.catch_up_decision(_pkt(2026, 11, 23, 16, 59))[0] is False
    # After that with nothing logged: run. Laptop woke at 21:00: still runs.
    assert runner.catch_up_decision(_pkt(2026, 11, 23, 17, 0))[0] is True
    assert runner.catch_up_decision(_pkt(2026, 11, 23, 21, 0))[0] is True

    # A successful manual run before the close (08:45 PKT) can't have today's prices,
    # so it must not block the after-close run
    _log_run(log_file, "2026-11-23T03:45:00+00:00", success=True)
    assert runner.catch_up_decision(_pkt(2026, 11, 23, 17, 30))[0] is True

    # Dry runs don't count; a failed run is retried; a successful run stops further runs
    _log_run(log_file, "2026-11-23T12:05:00+00:00", success=True, dry_run=True)
    _log_run(log_file, "2026-11-23T12:05:00+00:00", success=False)
    assert runner.catch_up_decision(_pkt(2026, 11, 23, 18))[0] is True
    _log_run(log_file, "2026-11-23T13:05:00+00:00", success=True)
    should_run, reason = runner.catch_up_decision(_pkt(2026, 11, 23, 19))
    assert should_run is False and "Already completed" in reason
    # Next trading day starts fresh
    assert runner.catch_up_decision(_pkt(2026, 11, 24, 17, 30))[0] is True

    # Friday runs from 18:00
    _log_run(log_file, "2026-11-26T12:05:00+00:00", success=True)
    assert runner.catch_up_decision(_pkt(2026, 11, 27, 17, 30))[0] is False
    assert runner.catch_up_decision(_pkt(2026, 11, 27, 18, 0))[0] is True


def test_catch_up_gives_up_for_the_day_after_three_failures(tmp_path: Path) -> None:
    runner, log_file = _catch_up_runner(tmp_path)
    for hour in (12, 13, 14):
        _log_run(log_file, f"2026-11-25T{hour}:05:00+00:00", success=False)
    should_run, reason = runner.catch_up_decision(_pkt(2026, 11, 25, 21))
    assert should_run is False and "Gave up" in reason
    # Early next morning there is still time before the open, so it tries again
    assert runner.catch_up_decision(_pkt(2026, 11, 26, 7))[0] is True


def test_missed_day_is_made_up_before_the_open(tmp_path: Path) -> None:
    """22 Dec 2026: the laptop was off all afternoon and came back just after midnight."""
    runner, log_file = _catch_up_runner(tmp_path)
    _log_run(log_file, "2026-12-21T12:05:00+00:00", success=True)

    should_run, reason = runner.catch_up_decision(_pkt(2026, 12, 23, 0, 12))
    assert should_run is True and "2026-12-22" in reason
    assert runner.catch_up_decision(_pkt(2026, 12, 23, 9, 0))[0] is True
    # Once the market is open the forecast would come too late: wait for the evening run
    assert runner.catch_up_decision(_pkt(2026, 12, 23, 9, 15))[0] is False
    # The night run counts for the 22nd, and the 23rd still gets its own run
    _log_run(log_file, "2026-12-22T19:15:00+00:00", success=True)
    assert runner.catch_up_decision(_pkt(2026, 12, 23, 1, 0))[0] is False
    assert runner.catch_up_decision(_pkt(2026, 12, 23, 17, 0))[0] is True


def test_missed_friday_is_made_up_on_the_weekend(tmp_path: Path) -> None:
    runner, _ = _catch_up_runner(tmp_path)
    should_run, reason = runner.catch_up_decision(_pkt(2026, 11, 22, 11))
    assert should_run is True and "2026-11-20" in reason


class _OldPricesOnly:
    """A price source that has not published the newest session yet."""

    source_name = "fake"

    def __init__(self, newest: Optional[datetime.date] = None) -> None:
        self.newest = newest
        self.asked: list[str] = []

    def fetch_historical(
        self, symbol: str, start_date: datetime.date, end_date: datetime.date, **_: Any
    ) -> pd.DataFrame:
        self.asked.append(symbol)
        if self.newest is None or self.newest < start_date:
            return pd.DataFrame()
        return _fake_prices(symbol, start_date, self.newest)


def _updater_with_history(tmp_path: Path, source: Any, symbols: list[str]) -> IncrementalUpdater:
    paths = ensure_directories(tmp_path / "data")
    for sym in symbols:
        history = _fake_prices(sym, datetime.date(2026, 10, 1), datetime.date(2026, 11, 18))
        write_parquet_atomic(history, paths["processed_prices"] / f"{sym}.parquet")
    return IncrementalUpdater(storage_paths=paths, collector=source)


def test_unpublished_prices_cost_three_requests_not_thirty(tmp_path: Path) -> None:
    symbols = ["OGDC", "PPL", "MARI", "HUBC", "FFC"]
    source = _OldPricesOnly()
    updater = _updater_with_history(tmp_path, source, symbols)
    assert updater.session_published(symbols, datetime.date(2026, 11, 19)) is False
    assert source.asked == ["OGDC", "PPL", "MARI"]


def test_one_answer_is_enough_when_prices_are_out(tmp_path: Path) -> None:
    source = _OldPricesOnly(newest=datetime.date(2026, 11, 19))
    updater = _updater_with_history(tmp_path, source, ["OGDC", "PPL"])
    assert updater.session_published(["OGDC", "PPL"], datetime.date(2026, 11, 19)) is True
    assert source.asked == ["OGDC"]
    # OGDC now has the session, so asking again costs nothing
    assert updater.session_published(["OGDC", "PPL"], datetime.date(2026, 11, 19)) is True
    assert source.asked == ["OGDC"]


def test_run_stops_when_prices_are_not_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without new prices nothing after the price step runs, so no forecast is repeated."""
    monkeypatch.setattr(IncrementalUpdater, "session_published", lambda *a, **k: False)
    runner = DailyPipelineRunner(data_dir=tmp_path / "data", retry_delay=0.01)
    report = runner.run_daily_pipeline(symbols=["OGDC"], continue_on_error=True)
    assert report is not None and not report.success
    assert [t.status for t in report.tasks][:2] == ["FAILED", "SKIPPED"]
    assert all(t.status == "SKIPPED" for t in report.tasks[1:])
    assert "not published yet" in str(report.tasks[0].error)


def test_catch_up_waits_quietly_for_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(IncrementalUpdater, "session_published", lambda *a, **k: False)
    runner, log_file = _catch_up_runner(tmp_path)
    assert runner.run_catch_up(now=_pkt(2026, 11, 23, 17, 0)) is None
    assert not log_file.exists()


def test_catch_up_runs_pipeline_once(tmp_path: Path, offline_network: Any) -> None:
    from zoneinfo import ZoneInfo

    now = datetime.datetime(2026, 11, 23, 17, 30, tzinfo=ZoneInfo("Asia/Karachi"))
    runner = DailyPipelineRunner(data_dir=tmp_path / "data", retry_delay=0.01)
    runner._target_symbols = ["OGDC"]

    report = runner.run_catch_up(now=now)
    assert report is not None and report.success

    log_lines = runner.log_file.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1
    assert '"dry_run": false' in log_lines[0]

    # Already done for that session: nothing runs and nothing is logged
    assert runner.run_catch_up(now=now + datetime.timedelta(hours=1)) is None
    assert len(runner.log_file.read_text(encoding="utf-8").splitlines()) == 1



def test_news_step_survives_one_source_failing(tmp_path: Path, offline_network: Any) -> None:
    """PSX announcements dropping the connection must not lose the RSS news."""
    offline_network.get(url__startswith=f"{DPSAnnouncementsCollector.BASE_URL}/company/").mock(
        side_effect=httpx.RemoteProtocolError("Server disconnected without sending a response.")
    )
    runner = DailyPipelineRunner(data_dir=tmp_path / "data", retry_delay=0.01, max_retries=1)

    result = runner.run_step(DailyPipelineStep.COLLECT_NEWS)

    assert result.status == "SUCCESS"
    assert "RSS" in result.message and "skipped PSX announcements" in result.message
    assert "calendar (payouts: 1, meetings: 0)" in result.message
    # Three pages in a row without an answer are enough: PSX gets no more requests.
    pages = [c for c in offline_network.calls if "/company/" in str(c.request.url)]
    assert len(pages) == DPSAnnouncementsCollector.MAX_FAILURES_IN_A_ROW


def test_news_step_survives_a_missing_calendar(tmp_path: Path, offline_network: Any) -> None:
    """The news is saved when SCS Trade does not answer for the dividend and meeting lists."""
    offline_network.post(f"{PAGE.format(name=PAYOUTS_PAGE)}/chartact").mock(
        return_value=httpx.Response(500)
    )
    runner = DailyPipelineRunner(data_dir=tmp_path / "data", retry_delay=0.01, max_retries=1)

    only = [DailyPipelineStep.COLLECT_NEWS]
    report = runner.run_daily_pipeline(symbols=["OGDC"], only_steps=only)

    assert report is not None
    task = report.tasks[0]
    assert task.status == "SUCCESS" and "DPS" in task.message
    assert "skipped dividend and meeting calendar" in task.message


class _NoKse100Ticker(_FakeTicker):
    def history(self, start: str, end: str, **kwargs: Any) -> pd.DataFrame:
        if self.ticker.startswith("^KSE"):
            return pd.DataFrame({"Close": []})
        return super().history(start, end, **kwargs)


def test_macro_step_passes_without_kse100(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing KSE-100 day is a warning, while missing USD/PKR or Brent still fails the step."""
    import yfinance

    monkeypatch.setattr(MarketMacroCollector, "_kse100_from_dps_home", lambda self, s, e: [])
    monkeypatch.setattr(MarketMacroCollector, "fetch_usd_pkr_reference", lambda self: None)
    runner = DailyPipelineRunner(data_dir=tmp_path / "data")

    monkeypatch.setattr(yfinance, "Ticker", _NoKse100Ticker)
    msg = runner._step_update_macro(dry_run=False)
    assert "no fresh data for KSE_100" in msg

    monkeypatch.setattr(yfinance, "Ticker", _FailingTicker)
    monkeypatch.setattr(DailyPipelineRunner, "_execute_with_retry", lambda self, fn, **_: fn())
    with pytest.raises(RuntimeError, match="USD_PKR"):
        runner._step_update_macro(dry_run=False)


def test_kse100_read_from_psx_home_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """With Yahoo empty, the home page gives the last close."""
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", _NoKse100Ticker)
    with respx.mock() as router:
        router.get(MarketMacroCollector.DPS_HOME_URL).mock(
            return_value=httpx.Response(200, text=HOME_HTML)
        )
        points = MarketMacroCollector().fetch_kse100(
            datetime.date(2026, 11, 1), datetime.date(2026, 11, 24)
        )

    # Saved before the open on Tue 24 Nov: only Monday's close is known.
    assert [(p.observation_date, p.value) for p in points] == [("2026-11-23", 177473.85)]


def test_psx_home_page_close_counts_after_the_session() -> None:
    """After the day has traded and the market has closed, the current value is that day's close."""
    from psx_predictor.macro.market_collector import parse_dps_home_kse100

    after_close = HOME_HTML.replace(
        '<div class="stats_label">Volume</div><div class="stats_value">0</div>',
        '<div class="stats_label">Volume</div><div class="stats_value">312,450,000</div>',
    ).replace("<div>Ready</div>", "<div>Closed</div>")
    days = [p.observation_date for p in parse_dps_home_kse100(after_close)]
    assert days == ["2026-11-23", "2026-11-24"]

    while_open = after_close.replace("<div>Closed</div>", "<div>Open</div>")
    assert [p.observation_date for p in parse_dps_home_kse100(while_open)] == ["2026-11-23"]


def test_company_page_announcements(tmp_path: Path) -> None:
    """Announcements come from the company page tabs, dated after the close and saved once."""
    collector = DPSAnnouncementsCollector(storage_paths=ensure_directories(tmp_path / "data"))
    with respx.mock() as router:
        route = router.get(f"{DPSAnnouncementsCollector.BASE_URL}/company/ENGROH").mock(
            return_value=httpx.Response(200, text=COMPANY_HTML)
        )
        first = collector.fetch_company_announcements(["ENGROH"])
        second = collector.fetch_company_announcements(["ENGROH"])

    assert route.call_count == 2
    assert first.new_announcements_added == first.total_fetched > 0
    assert second.new_announcements_added == 0
    anns = first.announcements
    assert {a.category for a in anns} == {"Financial Results", "Board Meetings", "Others"}
    assert all(a.symbol == "ENGROH" and a.company_name == "Engro Holdings Limited" for a in anns)
    assert all(a.announcement_time == DPSAnnouncementsCollector.DATE_ONLY_TIME for a in anns)
    board = next(a for a in anns if a.announcement_date == "2026-11-16")
    assert board.title.startswith("BOARD MEETING")
    assert board.document_url == "https://dps.psx.com.pk/download/document/289290.pdf"


def test_announcements_search_403_falls_back_to_company_pages(tmp_path: Path) -> None:
    collector = DPSAnnouncementsCollector(storage_paths=ensure_directories(tmp_path / "data"))
    with respx.mock() as router:
        router.post(DPSAnnouncementsCollector.ANNOUNCEMENTS_URL).mock(
            return_value=httpx.Response(403, text="Forbidden")
        )
        router.get(f"{DPSAnnouncementsCollector.BASE_URL}/company/ENGROH").mock(
            return_value=httpx.Response(200, text=COMPANY_HTML)
        )
        res = collector.fetch_announcements(symbol="ENGROH")

    assert res.new_announcements_added > 0
