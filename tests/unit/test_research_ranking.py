"""The ranking of the followed stocks, the track record of ratings, and research requests."""

import datetime as dt
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.companies.earnings import Books, Earnings, LastYear
from psx_predictor.companies.results import Period, Reading, ResultNote
from psx_predictor.companies.shariah import Ratio
from psx_predictor.research.due import Due, queue_due, research_due
from psx_predictor.research.facts import StockFacts, momentum
from psx_predictor.research.ranking import (
    BUY,
    HOLD,
    SELL,
    changes_since,
    load_ratings,
    rate,
    save_ratings,
)
from psx_predictor.research.requests import RequestQueue
from psx_predictor.research.store import ResearchFile, readable, validate_research_data
from psx_predictor.research.track import (
    OWN,
    RESEARCH,
    Call,
    load_track,
    outcomes,
    ranking_calls,
    summary,
    verdict,
    without_repeats,
)
from psx_predictor.research.valuation import FairValue, Range
from psx_predictor.scheduler.jobs import DailyPipelineStep
from psx_predictor.scheduler.notify import research_line
from psx_predictor.scheduler.runner import DailyPipelineRunner
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "research" / "OGDC_2026-11-20.json"
TODAY = dt.date(2026, 12, 24)
NOTE = ResultNote(0.0, "", "")


def _stock(i: int, eps: Optional[float] = None, middle: float = 200.0, **more: Any) -> StockFacts:
    """Stock number i of twelve; a higher number is better in every group."""
    earned = LastYear(float(i + 1) if eps is None else eps, TODAY, "last four quarters", False)
    facts = StockFacts(
        symbol=f"S{i:02d}",
        name="",
        sector="",
        price=100.0,
        price_day=dt.date(2026, 12, 23),
        accounts="Company",
        earned=earned,
        earned_company=earned,
        earned_group=None,
        years=[10.0, 10.0 + i],
        company_years={},
        books=Books(Earnings(), Earnings(), {}, 6, None),
        newest=Reading("Company", 10.0 + i, 10.0, 10.0 + i, NOTE),
        newest_period=Period("quarter", 2027, 1, dt.date(2026, 9, 30)),
        dividends=float(i),
        book=50.0 + i,
        book_accounts="Company",
        research_date=None,
        shariah=[Ratio("debt", 20.0 - i, 33.0)],
        momentum=i / 100,
        fair=FairValue(Range(middle * 0.7, middle, middle * 1.4), {}, Range(1, 1, 1)),
    )
    return replace(facts, **more)


# ------------------------------------------------------------------ ranking


def test_the_best_get_a_buy_and_the_weakest_a_sell() -> None:
    # The weakest three cost more than they are worth, the others less.
    table = rate([_stock(i, middle=50.0 if i < 3 else 200.0) for i in range(12)])
    assert table["symbol"].tolist() == [f"S{i:02d}" for i in range(11, -1, -1)]
    assert table["rating"].tolist() == [BUY] * 3 + [HOLD] * 6 + [SELL] * 3
    top = table.iloc[0]
    assert (top["score"], top["value"], top["momentum"]) == (100.0, 100.0, 100.0)
    assert (top["low"], top["middle"], top["high"]) == (140.0, 200.0, 280.0)
    assert set(table["date"]) == {"2026-12-23"}


def test_a_buy_must_earn_money_and_cost_less_than_it_is_worth() -> None:
    stocks = [_stock(i) for i in range(12)]
    stocks[11] = _stock(11, middle=90.0)  # the best stock is too expensive
    stocks[10] = _stock(10, eps=-1.0, years=[1.0, 30.0], momentum=0.5)
    table = rate(stocks).set_index("symbol")
    assert table.loc["S11", "rating"] == HOLD
    assert table.loc["S10", "rating"] == HOLD
    # The weakest stocks earn money and are cheap, so they are no SELL.
    assert table.loc["S00", "rating"] == HOLD
    assert table.loc["S09", "rating"] == BUY


def test_swinging_earnings_need_a_price_outside_the_range() -> None:
    def fair(low: float, high: float) -> FairValue:
        return FairValue(Range(low, 120.0, high), {}, Range(1, 1, 1))

    wide, cheap = fair(60.0, 400.0), fair(110.0, 400.0)
    assert wide.is_weak and cheap.is_weak
    stocks = [_stock(i) for i in range(12)]
    stocks[11], stocks[10] = _stock(11, fair=wide), _stock(10, fair=cheap)
    stocks[0] = _stock(0, fair=wide)
    stocks[1] = _stock(1, fair=FairValue(Range(5.0, 40.0, 90.0), {}, Range(1, 1, 1)))
    table = rate(stocks).set_index("symbol")
    assert table.loc[["S11", "S10", "S00", "S01"], "rating"].tolist() == [HOLD, BUY, HOLD, SELL]
    assert table["weak"].sum() == 4


def test_missing_numbers_do_not_count_against_a_stock() -> None:
    stocks = [_stock(i) for i in range(12)]
    stocks[6] = _stock(6, newest=None, years=[5.0], shariah=[])
    table = rate(stocks).set_index("symbol")
    assert np.isnan(table.loc["S06", "growth"]) and table.loc["S06", "rank"] == 6
    stocks[6] = _stock(6, newest=None, years=[5.0], momentum=None)
    assert "S06" not in rate(stocks)["symbol"].tolist()  # only two groups are left
    assert rate(stocks[:9]).empty


def test_saved_rankings_are_never_changed(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    table = rate([_stock(i) for i in range(12)])
    assert load_ratings(paths).empty
    assert save_ratings(paths, table)
    assert not save_ratings(paths, table.assign(rating=SELL))
    assert not save_ratings(paths, table.iloc[:0])
    assert SELL not in set(load_ratings(paths)["rating"])
    assert changes_since(load_ratings(paths)).empty
    moved = table.assign(date="2026-12-24")
    moved.loc[moved["symbol"] == "S11", "rating"] = HOLD
    assert save_ratings(paths, moved)
    assert changes_since(load_ratings(paths)).values.tolist() == [["S11", BUY, HOLD]]


def test_momentum_leaves_out_the_newest_month() -> None:
    closes = pd.Series([100.0] * 230 + [150.0] * 30 + [75.0] * 20)
    assert momentum(closes) == pytest.approx(0.5)
    assert momentum(closes.iloc[:200]) is None


# ------------------------------------------------------------------ track record


def _days(n: int) -> list[dt.date]:
    return [d.date() for d in pd.bdate_range("2026-01-01", periods=n)]


def test_a_rating_counts_from_the_next_close_against_the_index() -> None:
    days = _days(60)
    stock = pd.Series([50.0] + [100.0] * 21 + [120.0] * 38, index=days)
    index = pd.Series([90.0] + [100.0] * 21 + [110.0] * 38, index=days)
    table = outcomes([Call(OWN, "ABC", days[0], BUY)], {"ABC": stock}, index)
    row = table.iloc[0]
    assert row["start"] == days[1]
    # From 100 to 120 against 100 to 110. The jump on the first day was over before.
    assert row["ahead_1m"] == pytest.approx(0.10)
    assert np.isnan(row["ahead_3m"]) and row["ahead_now"] == pytest.approx(0.10)
    # A rating of the last day has no close after it yet.
    late = outcomes([Call(OWN, "ABC", days[-1], BUY)], {"ABC": stock}, index)
    assert late["start"].isna().all() and late["ahead_now"].isna().all()
    assert outcomes([Call(OWN, "XYZ", days[0], BUY)], {"ABC": stock}, index).empty


def test_repeated_ratings_count_once() -> None:
    first = dt.date(2026, 11, 23)
    calls = [
        Call(RESEARCH, "ABC", first, BUY),
        Call(RESEARCH, "ABC", first + dt.timedelta(days=23), BUY),  # says nothing new
        Call(RESEARCH, "ABC", first + dt.timedelta(days=24), SELL),
        Call(RESEARCH, "ABC", first + dt.timedelta(days=60), SELL),
        Call(RESEARCH, "XYZ", first, BUY),
    ]
    kept = without_repeats(calls)
    assert [(c.symbol, c.rating, (c.day - first).days) for c in kept] == [
        ("ABC", BUY, 0),
        ("XYZ", BUY, 0),
        ("ABC", SELL, 24),
        ("ABC", SELL, 60),
    ]


def test_the_first_ranking_of_a_month_counts() -> None:
    saved = pd.DataFrame(
        {
            "date": ["2026-12-24", "2026-12-28", "2027-01-01", "2027-01-04"],
            "symbol": "ABC",
            "rating": [BUY, SELL, HOLD, BUY],
        }
    )
    assert [(c.day.isoformat(), c.rating) for c in ranking_calls(saved)] == [
        ("2026-12-24", BUY),
        ("2027-01-01", HOLD),
    ]
    assert ranking_calls(saved.iloc[:0]) == []


def test_summary_and_verdict() -> None:
    def table(n: int) -> pd.DataFrame:
        rows = [
            {"source": OWN, "rating": BUY if i % 2 else SELL, "ahead_1m": 0.03 if i % 2 else 0.01}
            for i in range(n)
        ]
        return pd.DataFrame(rows).assign(ahead_3m=np.nan, ahead_6m=np.nan, ahead_now=0.0)

    done = summary(table(40)).set_index("rating")
    assert done.loc[BUY, "count_1m"] == 20 and done.loc[BUY, "mean_1m"] == pytest.approx(0.03)
    assert done.loc[SELL, "led_1m"] == 1.0 and done.loc[SELL, "count_3m"] == 0
    assert "did 2.0 points better" in verdict(table(40), OWN)
    assert "too few to judge" in verdict(table(12), OWN)
    assert verdict(table(12), OWN, 3) == "No rating is 3 months old yet."


def test_the_track_reads_research_files_and_prices(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    days = pd.bdate_range("2026-11-02", "2026-12-23").strftime("%Y-%m-%d")
    prices = pd.DataFrame({"trade_date": days, "close": np.linspace(100, 120, len(days))})
    write_parquet_atomic(prices, paths["processed_prices"] / "OGDC.parquet")
    file = _file("2026-11-20")
    assert load_track(paths, [file]).empty  # no index yet
    macro = pd.DataFrame({"session_date": days, "kse100_index": 1000.0})
    write_parquet_atomic(macro, paths["processed_macro"] / "macro_daily.parquet")
    row = load_track(paths, [file]).iloc[0]
    assert (row["symbol"], row["rating"], row["start"]) == ("OGDC", BUY, dt.date(2026, 11, 23))
    assert row["ahead_1m"] > 0.05


# ------------------------------------------------------------------ research requests


def _file(day: str, covered: str = "2026-09-30") -> ResearchFile:
    data = json.loads(FIXTURE.read_text())
    data["research_date"] = day
    data["fundamentals"]["latest_period_end"] = covered
    report, errors, _ = validate_research_data(data)
    assert report is not None and not errors
    return ResearchFile(Path(f"OGDC_{day}.json"), "OGDC", report.research_date, report)


def _notices(*days: str) -> pd.DataFrame:
    return pd.DataFrame(
        [["n", "OGDC", "Financial Results", dt.date.fromisoformat(d), True] for d in days],
        columns=["id", "symbol", "title", "day", "is_result"],
    )


def test_reasons_for_new_research() -> None:
    facts = {"OGDC": _stock(1)}
    fresh = [_file("2026-12-16"), _file("2026-11-20", covered="2026-06-30")]
    assert research_due(["OGDC"], fresh, _notices("2026-10-28"), facts, TODAY) == []
    (none,) = research_due(["PPL"], fresh, _notices(), facts, TODAY)
    assert none.reason == "There is no research on this stock yet."
    (result,) = research_due(["OGDC"], fresh, _notices("2026-12-20"), facts, TODAY)
    assert "result on 20 Dec 2026, after the research of 16 Dec 2026" in result.reason
    (missed,) = research_due(
        ["OGDC"], [_file("2026-12-16", covered="2026-06-30")], _notices(), facts, TODAY
    )
    assert "misses the result to 30 Sep 2026" in missed.reason
    (old,) = research_due(["OGDC"], fresh, _notices(), facts, dt.date(2027, 2, 20))
    assert old.reason == "The research is 66 days old."


def test_a_request_is_made_once_for_each_reason(tmp_path: Path) -> None:
    queue = RequestQueue(tmp_path / "research")
    today = dt.datetime.now(dt.timezone.utc).date()
    due = Due("OGDC", "The research is 66 days old.", today - dt.timedelta(days=3))
    assert queue_due(queue, [due], {"OGDC": replace(_stock(1), symbol="OGDC")}) == [due]
    (request,) = queue.list()
    assert request.symbols == ["OGDC"] and "66 days old" in request.note
    assert "## Official numbers" in queue.prompt(request.id)
    assert queue_due(queue, [due], {}) == []
    # Cancelled: not again for the same reason, but for a later one.
    queue.set_status(request.id, "cancelled")
    assert queue_due(queue, [due], {}) == []
    later = due._replace(since=today + dt.timedelta(days=1))
    assert queue_due(queue, [later], {}) == [later]


def test_the_alert_names_stocks_that_wait_for_research(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    assert research_line(paths) is None
    RequestQueue(paths["root"] / "research").add("research", ["OGDC", "PPL"])
    assert str(research_line(paths)).startswith("New research needed: OGDC, PPL.")


def test_the_daily_step_ranks_and_asks_for_research(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = ensure_directories(tmp_path)
    (tmp_path / "research").mkdir(exist_ok=True)
    shutil.copy(FIXTURE, tmp_path / "research" / FIXTURE.name)
    stocks = {f"S{i:02d}": _stock(i) for i in range(12)}
    monkeypatch.setattr("psx_predictor.research.facts.load_facts", lambda *a, **k: stocks)
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path))
    runner = DailyPipelineRunner()
    done = runner.run_step(DailyPipelineStep.RANK_STOCKS)
    assert done.status == "SUCCESS", done.message
    assert "Ranked 12 stocks: 3 BUY, 9 HOLD, 0 SELL; asked for new research on" in done.message
    assert "AIRLINK" in done.message
    assert len(load_ratings(paths)) == 12
    again = runner.run_step(DailyPipelineStep.RANK_STOCKS)
    assert "asked for" not in again.message


def test_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path))
    res = CliRunner().invoke(app, ["research", "due"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "30 of 30 stocks need new research." in res.output
    res = CliRunner().invoke(app, ["research", "rank"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "not enough company figures" in res.output
    stocks = {f"S{i:02d}": _stock(i) for i in range(12)}
    monkeypatch.setattr("psx_predictor.research.facts.load_facts", lambda *a, **k: stocks)
    res = CliRunner().invoke(app, ["research", "rank"], env={"COLUMNS": "200"})
    assert res.exit_code == 0 and "S11" in res.output and "140 / 200 / 280" in res.output


def test_wrongly_saved_signs_are_repaired() -> None:
    assert readable("9M â€“ FY26, â€œgoodâ€\x9d, 2 Ã— 3") == "9M – FY26, “good”, 2 × 3"
    assert readable("café – “fine” â") == "café – “fine” â"
