"""Company figures, results notices and the dividend and meeting calendar."""

import datetime as dt
from pathlib import Path

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.companies import events
from psx_predictor.companies.figures import compared, load_figures, parse_figures, save_figures
from psx_predictor.companies.notices import load_notices
from psx_predictor.companies.results import (
    change_text,
    describe,
    notice_period,
    result_notes,
    results_table,
    title_period,
    year_end_month,
)
from psx_predictor.news.calendar import PKT_TZ
from psx_predictor.news.dps_announcements import DPSAnnouncementsCollector
from psx_predictor.news.processor import NewsNLPProcessor
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "psx"
OGDC_PAGE = (FIXTURES / "dps_company_OGDC_financials.html").read_text(encoding="utf-8")
TODAY = dt.date(2026, 12, 24)
QUARTER_NOTICE = "Financial Results for the Quarter Ended September 30, 2026"
YEAR_NOTICE = "FINANCIAL RESULTS FOR THE YEAR ENDED JUNE 30, 2026"


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    return ensure_directories(tmp_path)


def _save_notices(paths: dict[str, Path], *notices: tuple[str, str, str]) -> None:
    rows = [
        {
            "announcement_id": f"n{i}",
            "symbol": symbol,
            "company_name": symbol,
            "title": title,
            "announcement_date": day,
            "announcement_time": "11:59 PM",
            "category": "Others",
        }
        for i, (symbol, title, day) in enumerate(notices)
    ]
    write_parquet_atomic(pd.DataFrame(rows), paths["raw_announcements"] / "announcements.parquet")


# ---- Figures from the company page ----


def test_figures_are_read_from_the_company_page() -> None:
    figures = parse_figures(OGDC_PAGE, "ogdc")
    assert len(figures) == 8 and set(figures["symbol"]) == {"OGDC"}
    newest = figures[(figures["kind"] == "quarter") & (figures["fiscal_year"] == 2027)].iloc[0]
    assert (newest["quarter"], newest["eps"], newest["profit"]) == (1, 13.60, 58_513_345)
    assert parse_figures("<html><body>no table</body></html>", "OGDC").empty


def test_a_loss_in_brackets_is_negative() -> None:
    page = OGDC_PAGE.replace(">13.60<", ">(1.25)<").replace(">8.91<", ">-<")
    figures = parse_figures(page, "OGDC").query("kind == 'quarter'").set_index("fiscal_year")
    assert figures.loc[2027, "eps"] == -1.25
    first_2026 = figures.loc[2026].query("quarter == 1").iloc[0]
    assert pd.isna(first_2026["eps"]) and first_2026["profit"] == 38_304_846


def test_an_empty_sales_row_gives_way_to_total_income() -> None:
    table = (
        "<table><tr><th></th><th>Q3 2026</th></tr><tr><td>Sales</td><td></td></tr>"
        "<tr><td>Total Income</td><td>3,536,542</td></tr><tr><td>EPS</td><td>2.86</td></tr></table>"
    )
    row = parse_figures(f'<div id="financials">{table}</div>', "ENGROH").iloc[0]
    assert (row["sales"], row["eps"]) == (3_536_542, 2.86)
    assert pd.isna(row["profit"])  # some pages have no profit row at all


def test_saved_figures_keep_the_first_day_and_take_corrections(paths: dict[str, Path]) -> None:
    fresh = parse_figures(OGDC_PAGE, "OGDC")
    assert save_figures(paths, fresh, dt.date(2026, 10, 30)) == 8
    corrected = parse_figures(OGDC_PAGE.replace(">13.60<", ">13.55<"), "OGDC")
    assert save_figures(paths, corrected, TODAY) == 0
    table = compared(load_figures(paths), "OGDC")
    assert table.iloc[0]["eps"] == 13.55 and table.iloc[0]["first_seen"] == "2026-10-30"
    assert list(zip(table["kind"], table["fiscal_year"], table["quarter"], strict=True))[:3] == [
        ("quarter", 2027, 1),
        ("year", 2026, 4),
        ("quarter", 2026, 3),
    ]
    assert table.iloc[0]["eps_before"] == 8.91
    assert table.iloc[1]["eps_change"] == pytest.approx(56.35 / 39.50 - 1)


# ---- Which period a notice is about ----


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (QUARTER_NOTICE, (None, dt.date(2026, 9, 30))),
        ("Financial Results for the 3rd Quarter ended 30-09-2026", (3, dt.date(2026, 9, 30))),
        ("Results for the Half Year ended 2026-06-30", (2, dt.date(2026, 6, 30))),
        ("Financial Results for the 1st Quarter Ended 30th Sept, 2026", (1, dt.date(2026, 9, 30))),
        ("Financial Results for the Quarter Ended", (None, None)),
        ("Results for the year ended February 31, 2026", (4, None)),
    ],
)
def test_title_period(title: str, expected: tuple[int | None, dt.date | None]) -> None:
    assert title_period(title) == expected


def test_notices_follow_the_companys_own_financial_year() -> None:
    june = year_end_month([QUARTER_NOTICE, YEAR_NOTICE])
    december = year_end_month(["Results for the Half Year ended June 30, 2026"])
    assert (june, december) == (6, 12)
    announced = dt.date(2026, 10, 28)
    assert notice_period(QUARTER_NOTICE, announced, 6)[:3] == ("quarter", 2027, 1)
    assert notice_period(QUARTER_NOTICE, announced, 12)[:3] == ("quarter", 2026, 3)
    assert notice_period(YEAR_NOTICE, dt.date(2026, 8, 27), 6)[:3] == ("year", 2026, 4)
    # Without a date in the title it is the quarter that ended last.
    assert notice_period("Financial Results", dt.date(2027, 2, 9), 12)[:3] == ("year", 2026, 4)


def test_year_end_from_the_figures_when_no_notice_says_it() -> None:
    figures = parse_figures(OGDC_PAGE, "OGDC")
    assert year_end_month([QUARTER_NOTICE], figures, TODAY) == 6
    assert year_end_month([], figures, None) is None


# ---- Good or bad ----


@pytest.mark.parametrize(
    ("eps", "before", "label", "part"),
    [
        (13.6, 8.91, "POSITIVE", "53% more than a year before (Rs 8.91)"),
        (5.0, 8.0, "NEGATIVE", "38% less than a year before"),
        (8.0, 7.9, "NEUTRAL", "about the same as a year before"),
        (9.0, 2.0, "POSITIVE", "4.5 times as much as a year before"),
        (-3.0, 2.0, "NEGATIVE", "Lost Rs 3.00 per share"),
        (5.7, -1.2, "POSITIVE", "after a loss of Rs 1.20 a year before"),
        (-1.0, -2.0, "POSITIVE", "after a loss of Rs 2.00 a year before"),
        (1.0, None, "NEUTRAL", "Earned Rs 1.00 per share in the quarter to 30 Sep 2026."),
    ],
)
def test_describe(eps: float, before: float | None, label: str, part: str) -> None:
    note = describe(eps, before, "quarter", dt.date(2026, 9, 30))
    assert note.label == label and part in note.text
    assert -1 <= note.score <= 1


@pytest.mark.parametrize(
    ("eps", "before", "shown"),
    [
        (13.6, 8.91, "+53%"),
        (174.89, 13.62, "12.8 times"),
        (2.34, -0.11, "was a loss"),
        (-1.0, 2.0, "now a loss"),
        (-1.0, -2.0, "smaller loss"),
        (-3.0, -2.0, "larger loss"),
        (1.0, None, "—"),
        (1.0, 0.0, "—"),
    ],
)
def test_change_text(eps: float, before: float | None, shown: str) -> None:
    assert change_text(eps, before) == shown


def test_results_table_and_notes(paths: dict[str, Path]) -> None:
    save_figures(paths, parse_figures(OGDC_PAGE, "OGDC"), TODAY)
    _save_notices(
        paths,
        ("OGDC", QUARTER_NOTICE, "2026-10-30"),
        ("OGDC", YEAR_NOTICE, "2026-09-04"),
        ("OGDC", "Board Meeting", "2026-10-20"),
        ("PPL", QUARTER_NOTICE, "2026-10-29"),
    )
    notices, figures = load_notices(paths), load_figures(paths)
    table = results_table(figures, notices, TODAY, ["OGDC", "PPL"])
    assert table["symbol"].tolist() == ["OGDC"]
    row = table.iloc[0]
    assert row["announced"] == dt.date(2026, 10, 30)
    assert row["period_end"] == dt.date(2026, 9, 30)
    assert row["change"] == "+53%"
    notes = result_notes(figures, notices, TODAY)
    assert set(notes) == {"n0", "n1"}
    assert "the year to 30 Jun 2026, 43% more" in notes["n1"].text


def test_results_notices_are_tagged_by_the_earnings(paths: dict[str, Path]) -> None:
    """The figures can come a day after the notice; the next run then changes the tag."""
    _save_notices(paths, ("OGDC", QUARTER_NOTICE, "2026-10-30"))
    processor = NewsNLPProcessor(storage_paths=paths)
    assert processor.process_all().results_read == 0
    save_figures(paths, parse_figures(OGDC_PAGE, "OGDC"), TODAY)
    assert processor.process_all().results_read == 1
    saved = read_parquet(paths["processed_news"] / "news_signals.parquet").iloc[0]
    assert saved["sentiment_label"] == "POSITIVE" and "53% more" in saved["detail"]


# ---- Reading the company pages slowly ----


def _collector(
    paths: dict[str, Path], answers: list[int], monkeypatch: pytest.MonkeyPatch
) -> tuple[DPSAnnouncementsCollector, list[str], list[float]]:
    asked: list[str] = []
    waits: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(answers[len(asked) - 1], text=OGDC_PAGE)

    monkeypatch.setattr("psx_predictor.news.dps_announcements.time.sleep", waits.append)
    client = httpx.Client(transport=httpx.MockTransport(answer))
    return DPSAnnouncementsCollector(storage_paths=paths, client=client), asked, waits


def test_pages_are_read_with_pauses(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    collector, asked, waits = _collector(paths, [200, 500, 200], monkeypatch)
    result = collector.fetch_company_announcements(["OGDC", "PPL", "MARI"])
    assert asked == ["OGDC", "PPL", "MARI"]
    assert waits == [collector.PAGE_PAUSE_SECONDS, collector.PAGE_BACKOFF_SECONDS]
    assert min(waits) >= 4
    assert result.new_figures == 16


def test_stops_asking_when_psx_does_not_answer(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    collector, asked, _ = _collector(paths, [200] + [503] * 9, monkeypatch)
    collector.fetch_company_announcements(["OGDC", "A", "B", "C", "D", "E"])
    assert asked == ["OGDC", "A", "B", "C"]


# ---- Calendar ----


def _ms(day: dt.date) -> str:
    midnight = dt.datetime.combine(day, dt.time(), tzinfo=PKT_TZ)
    return f"/Date({int(midnight.timestamp() * 1000)})/"


def _payout(symbol: str, day: str, dividend: str = "", bonus: str = "", right: str = "") -> dict:
    return {
        "company_code": symbol,
        "company_name": f"{symbol}  Limited",
        "bm_dividend": dividend,
        "bm_bonus": bonus,
        "bm_right_per": right,
        "bm_bc_exp": day,
    }


def _meeting(symbol: str, day: dt.date, period: str = "") -> dict:
    return {
        "company_code": symbol,
        "company_name": symbol,
        "bm_date": _ms(day),
        "bm_time": "11.00 A.M",
        "bm_place": "KARACHI",
        "bm_quarter_number": period,
    }


def _update(paths: dict[str, Path], payouts: list, meetings: list, day: int = 23) -> dict[str, int]:
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"d": payouts if "xDates" in request.url.path else meetings}
        )

    client = httpx.Client(transport=httpx.MockTransport(answer))
    now = dt.datetime(2026, 12, day, 18, 0, tzinfo=PKT_TZ)
    return events.update_events(paths, client, now, pause=0)


def test_calendar_shows_what_is_coming(paths: dict[str, Path]) -> None:
    _save_notices(paths, ("SYS", "Notice of Extraordinary General Meeting (EOGM)", "2026-12-09"))
    counts = _update(
        paths,
        [
            _payout("LUCK", "11 Jan 2027", "250%"),
            _payout("HUBC", "28 Dec 2026", "50%", "10%", "20.4%"),
            _payout("OTHER", "11 Jan 2027", "10%"),
            _payout("OGDC", "10 Nov 2026", "50%"),
            _payout("PPL", "not a date", "50%"),
        ],
        [
            _meeting("SYS", dt.date(2026, 12, 30)),
            _meeting("MEBL", dt.date(2027, 2, 10), "FY26"),
            _meeting("FFC", dt.date(2026, 12, 29)),
            _meeting("FFL", dt.date(2027, 6, 1), "1Q27"),
        ],
    )
    assert counts == {"payouts": 4, "meetings": 4}
    actions = pd.DataFrame(
        [{"symbol": "LUCK", "ex_date": "2027-01-11", "kind": "dividend", "value": 5.0}]
    )
    write_parquet_atomic(actions, paths["processed_corporate_actions"] / events.ACTIONS_FILENAME)

    followed = ["LUCK", "HUBC", "OGDC", "PPL", "SYS", "MEBL", "FFC", "FFL"]
    coming = events.coming_up(paths, followed, TODAY, load_notices(paths))
    assert coming[["date", "symbol", "kind", "what", "note"]].values.tolist() == [
        [
            "2026-12-28",
            "HUBC",
            "payout",
            "Dividend 50% of the face value and Bonus shares 10% and Right issue 20.4%",
            "Only for shares bought by Thu 24 Dec",
        ],
        [
            "2026-12-29",
            "FFC",
            "meeting",
            "Meeting of the board or the shareholders",
            "11:00 AM, Karachi",
        ],
        ["2026-12-30", "SYS", "meeting", "Shareholders' meeting", "11:00 AM, Karachi"],
        [
            "2027-01-11",
            "LUCK",
            "payout",
            "Dividend Rs 5.00 per share (250%)",
            "Only for shares bought by Fri 8 Jan",
        ],
        ["2027-02-10", "MEBL", "results", "Board meets on the results (FY26)", "11:00 AM, Karachi"],
    ]


def test_moved_events_disappear_and_past_ones_stay(paths: dict[str, Path]) -> None:
    first = [_payout("OGDC", "10 Nov 2026", "50%"), _payout("PPL", "5 Jan 2027", "20%")]
    _update(paths, first, [_meeting("SYS", dt.date(2026, 12, 30))], day=23)
    _update(
        paths, [_payout("PPL", "8 Jan 2027", "20%")], [_meeting("SYS", dt.date(2027, 1, 6))], day=24
    )
    coming = events.coming_up(paths, ["OGDC", "PPL", "SYS"], TODAY)
    assert coming[["date", "symbol"]].values.tolist() == [
        ["2027-01-06", "SYS"],
        ["2027-01-08", "PPL"],
    ]
    past = events.past_payouts(
        paths, ["OGDC", "PPL"], TODAY, {"OGDC": pd.Series([250.0], index=["2026-11-09"])}
    )
    assert past["symbol"].tolist() == ["OGDC"]
    assert pd.isna(past["yield"].iloc[0])  # the face value of OGDC is not known here


def test_past_payouts_show_the_yield(paths: dict[str, Path]) -> None:
    _update(paths, [_payout("OGDC", "10 Nov 2026", "50%")], [])
    actions = pd.DataFrame(
        [{"symbol": "OGDC", "ex_date": "2026-11-10", "kind": "dividend", "value": 5.0}]
    )
    write_parquet_atomic(actions, paths["processed_corporate_actions"] / events.ACTIONS_FILENAME)
    closes = {"OGDC": pd.Series([250.0, 245.0], index=["2026-11-09", "2026-11-10"])}
    row = events.past_payouts(paths, ["OGDC"], TODAY, closes).iloc[0]
    assert (row["rupees"], row["yield"]) == (5.0, 0.02)


def test_an_error_page_does_not_wipe_the_calendar(paths: dict[str, Path]) -> None:
    _update(paths, [_payout("OGDC", "11 Jan 2027", "50%")], [])
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"d": "error"}))
    )
    with pytest.raises(ValueError):
        events.update_events(paths, client, pause=0)
    assert len(events.load_payouts(paths)) == 1


@pytest.mark.parametrize(
    ("raw", "shown"),
    [("11.00 A.M", "11:00 AM"), ("12.00 Noon", "12:00 noon"), ("5:30 P.M.", "5:30 PM"), ("", "")],
)
def test_clock(raw: str, shown: str) -> None:
    assert events._clock(raw) == shown


def test_calendar_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path))
    runner = CliRunner()
    empty = runner.invoke(app, ["calendar", "show"])
    assert empty.exit_code == 0 and "No company figures yet" in empty.output
    paths = ensure_directories(tmp_path)
    save_figures(paths, parse_figures(OGDC_PAGE, "OGDC"), TODAY)
    _save_notices(paths, ("OGDC", QUARTER_NOTICE, "2026-10-30"))
    shown = runner.invoke(app, ["calendar", "show"])
    assert shown.exit_code == 0 and "13.60" in shown.output
