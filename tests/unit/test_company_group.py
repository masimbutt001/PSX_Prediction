"""Group results from PSX's list of financial announcements, beside the company's own."""

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from psx_predictor.companies.figures import COLUMNS as FIGURE_COLUMNS
from psx_predictor.companies.group import (
    URL,
    Earned,
    GroupEarnings,
    company_key,
    load_announced,
    load_group,
    parse_announced,
    update_announced,
)
from psx_predictor.companies.results import Period, result_notes, results_table
from psx_predictor.storage.paths import ensure_directories

TODAY = dt.date(2026, 12, 24)
SEP, JUN = dt.date(2026, 9, 30), dt.date(2026, 6, 30)


def _row(name: str, period: str, profit: str, eps: str) -> str:
    cells = [name, "10:00:00", period, "-", profit, profit, eps, "-", "-"]
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def _page(*days: tuple[str, list[str]]) -> str:
    body = "".join(
        f'<tr><th colspan="9"><h4> {day}</h4></th></tr>' + "".join(rows) for day, rows in days
    )
    return f"<table><thead><tr><td>Company</td><td>Time</td></tr></thead>{body}</table>"


# The real layout and numbers of October to December 2026.
PAGE = _page(
    (
        "Dec 18, 2026",
        [
            _row(
                "JDW Sugar Mills Limited",
                "30/09/2026(YR)",
                "3,712.45  - 5,802.74 ",
                "lidated EPS = 64.07 - solidated EPS = 100.43",
            )
        ],
    ),
    ("Nov 23, 2026", [_row("The Hub Power Company Limited", "30/06/2027(YR)", "-", "-")]),
    (
        "Oct 28, 2026",
        [
            _row("Air Link Communication LimitedXD", "30/09/2026(IQ)", "1,018.602 (CS)", " 2.58"),
            _row("Air Link Communication Limited", "30/09/2026(IQ)", "1,986.852 (UCS)", " 5.03"),
            _row("Maple Leaf Cement Factory Limited", "30/09/2026(IQ)", "4,206.668", " 3.54"),
            _row("National Refinery Limited", "30/06/2025(IIIQ)", "11,569.765", " 144.68"),
            _row("Systems Limited", "30/09/2026(IIIQ)", "4,993.692 (UCS)", " 3.26"),
            _row("Systems Limited", "30/09/2026(IIIQ)", "9,084.900 (CS)", " 5.93"),
            _row("Fauji Cement Company Limited", "30/09/2026(IQ)", "4,958.143", " 2.02"),
            # PSX swapped the two words here: 14.27 is the group.
            _row("Fatima Fertilizer Company Limited", "30/09/2026(IIIQ)", "1 (CS)", " 9.68"),
            _row("Fatima Fertilizer Company Limited", "30/09/2026(IIIQ)", "1 (UCS)", " 14.27"),
        ],
    ),
    (
        "Sep 29, 2026",
        [
            _row("Air Link Communication Limited", "30/06/2026(YR)", "6,225.860 (CS)", " 15.75"),
            _row("Air Link Communication Limited", "30/06/2026(YR)", "3,559.784 (CS)", " 9.01"),
        ],
    ),
    (
        "Aug 27, 2026",
        [
            _row("Systems Limited", "30/06/2026(HYR)", "6,050.394 (CS)", " 3.95"),
            _row("Systems Limited", "30/06/2026(HYR)", "3,460.546 (UCS)", " 2.26"),
            _row("Fatima Fertilizer Company Limited", "30/06/2026(HYR)", "1 (CS)", " 9.73"),
            _row("Fatima Fertilizer Company Limited", "30/06/2026(HYR)", "1 (UCS)", " 6.30"),
        ],
    ),
)

# Company-alone numbers as the PSX company pages show them.
ALONE = [
    ("AIRLINK", "quarter", 2026, 1, 1.54),
    ("AIRLINK", "quarter", 2027, 1, 5.03),
    ("AIRLINK", "year", 2025, 4, 7.00),
    ("AIRLINK", "year", 2026, 4, 9.01),
    ("MLCF", "quarter", 2026, 1, 2.49),
    ("MLCF", "quarter", 2027, 1, 2.04),
    ("SYS", "quarter", 2025, 3, 1.36),
    ("SYS", "quarter", 2026, 1, 1.10),
    ("SYS", "quarter", 2026, 2, 1.16),
    ("SYS", "quarter", 2026, 3, 1.00),
    ("FATIMA", "quarter", 2025, 3, 4.54),
    ("FATIMA", "quarter", 2026, 1, 3.10),
    ("FATIMA", "quarter", 2026, 2, 3.19),
    ("FATIMA", "quarter", 2026, 3, 3.38),
    ("FCCL", "quarter", 2026, 1, 1.35),
    ("FCCL", "quarter", 2027, 1, 2.02),
]
NAMES = {
    "AIRLINK": {"air link communication"},
    "MLCF": {"maple leaf cement factory"},
    "SYS": {"systems"},
    "FATIMA": {"fatima fertilizer company"},
    "FCCL": {"fauji cement company"},
}
RESEARCH = {
    # The newest file does not agree with PSX, so the older one is used.
    "AIRLINK": [
        [(SEP, 3.10, None), (dt.date(2025, 9, 30), 9.99, None)],
        [(SEP, 2.58, -35.7), (dt.date(2025, 9, 30), 4.01, None)],
    ],
    "SYS": [[(SEP, 1.98, 4.2), (dt.date(2025, 9, 30), 1.90, None)]],
}


def _figures() -> pd.DataFrame:
    rows = [[s, k, y, q, None, None, eps, "2026-12-24"] for s, k, y, q, eps in ALONE]
    return pd.DataFrame(rows, columns=FIGURE_COLUMNS)


def _group(research: Any = None) -> GroupEarnings:
    return GroupEarnings(parse_announced(PAGE), _figures(), NAMES, research)


def _notices(*rows: tuple[str, str, dt.date]) -> pd.DataFrame:
    return pd.DataFrame(
        [(f"n{i}", *row, True) for i, row in enumerate(rows)],
        columns=["id", "symbol", "title", "day", "is_result"],
    )


FOUR = ["AIRLINK", "MLCF", "SYS", "FCCL"]
NOTICES = _notices(
    (
        "AIRLINK",
        "Financial Results for the Quarter Ended September 30, 2026",
        SEP + dt.timedelta(28),
    ),
    ("AIRLINK", "Financial Results for the Year Ended June 30, 2026", dt.date(2026, 9, 29)),
    (
        "MLCF",
        "Financial Results for the 1st Quarter Ended September 30, 2026",
        dt.date(2026, 10, 27),
    ),
    (
        "SYS",
        "Financial Results for the 3rd Quarter Ended September 30, 2026",
        dt.date(2026, 10, 26),
    ),
    (
        "FCCL",
        "Financial Results for the 1st Quarter Ended September 30, 2026",
        dt.date(2026, 10, 27),
    ),
)


def test_the_list_says_whose_accounts_a_number_is_from() -> None:
    table = parse_announced(PAGE)
    jdw = table[table["company"] == "jdw sugar mills"]
    assert list(zip(jdw["scope"], jdw["eps"], strict=True)) == [
        ("company", 64.07),
        ("group", 100.43),
    ]
    assert jdw["announced"].tolist() == ["2026-12-18"] * 2
    # Rows without a result and periods that are typing errors are left out.
    assert not table["company"].isin(["hub power company", "national refinery"]).any()


@pytest.mark.parametrize(
    "name",
    ["The Searle Company Limited", "Searle Company Ltd.", "THE SEARLE COMPANY LIMITEDXD"],
)
def test_company_key(name: str) -> None:
    assert company_key(name) == "searle company"
    assert company_key("Oil & Gas Development") == company_key("Oil and Gas Development Ltd")


@pytest.mark.parametrize(
    ("symbol", "period", "year_end", "expected"),
    [
        # First quarter: the list has it as it is.
        ("AIRLINK", Period("quarter", 2027, 1, SEP), 6, Earned(2.58, 4.01)),
        # Both rows say "CS"; the one that equals the company page is the company alone.
        ("AIRLINK", Period("year", 2026, 4, JUN), 6, Earned(15.75, None)),
        # Only one number is listed, and it is not the company's own.
        ("MLCF", Period("quarter", 2027, 1, SEP), 6, Earned(3.54, None)),
        # Nine months less the first half.
        ("SYS", Period("quarter", 2026, 3, SEP), 12, Earned(1.98, 1.90)),
        ("FATIMA", Period("quarter", 2026, 3, SEP), 12, Earned(4.54, None)),
        # A company without a group, and one that is not on the list.
        ("FCCL", Period("quarter", 2027, 1, SEP), 6, None),
        ("OGDC", Period("quarter", 2027, 1, SEP), 6, None),
    ],
)
def test_group_number_of_a_period(
    symbol: str, period: Period, year_end: int, expected: Earned | None
) -> None:
    assert _group(RESEARCH).find(symbol, period, year_end) == expected


def test_research_with_a_growth_that_does_not_fit_is_not_used() -> None:
    odd = {"SYS": [[(SEP, 1.98, 45.0), (dt.date(2025, 9, 30), 1.90, None)]]}
    assert _group(odd).find("SYS", Period("quarter", 2026, 3, SEP), 12) == Earned(1.98, None)


def test_results_follow_the_group() -> None:
    table = results_table(_figures(), NOTICES, TODAY, FOUR, _group(RESEARCH))
    rows = table.set_index("symbol")
    assert rows["accounts"].to_dict() == {
        "FCCL": "Company",
        "SYS": "Group",
        "MLCF": "Group",
        "AIRLINK": "Group",
    }
    # The company alone earned three times as much, the group less.
    assert rows.at["AIRLINK", "label"] == "NEGATIVE"
    assert rows.at["AIRLINK", "text"] == (
        "The group earned Rs 2.58 per share in the quarter to 30 Sep 2026, 36% less than a year "
        "before (Rs 4.01). The company alone earned Rs 5.03 (a year before: Rs 1.54)."
    )
    assert rows.at["SYS", "label"] == "NEUTRAL" and rows.at["SYS", "eps_alone"] == 1.00
    # No year before for the group: no verdict instead of a wrong one.
    assert rows.at["MLCF", "label"] == "NEUTRAL" and rows.at["MLCF", "change"] == "—"
    assert "Its number of a year before is not known." in rows.at["MLCF", "text"]
    assert rows.at["FCCL", "change"] == "+50%"
    assert table["symbol"].iloc[0] == "FCCL" and table["symbol"].iloc[-1] == "AIRLINK"

    notes = result_notes(_figures(), NOTICES, TODAY, _group(RESEARCH))
    assert notes["n0"].text == rows.at["AIRLINK", "text"]
    assert notes["n1"].label == "NEUTRAL" and "Rs 15.75" in notes["n1"].text


def test_a_group_close_to_the_company_keeps_the_company_verdict() -> None:
    page = _page(
        (
            "Oct 27, 2026",
            [
                _row("Fauji Cement Company Limited", "30/09/2026(IQ)", "1 (CS)", " 2.20"),
                _row("Fauji Cement Company Limited", "30/09/2026(IQ)", "1 (UCS)", " 2.02"),
            ],
        )
    )
    group = GroupEarnings(parse_announced(page), _figures(), NAMES)
    row = results_table(_figures(), NOTICES, TODAY, ["FCCL"], group).iloc[0]
    assert row["accounts"] == "Company" and row["change"] == "+50%"


def test_one_request_per_run_and_nothing_twice(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    asked: list[str] = []
    answers = [PAGE, PAGE, "<html>Service not available</html>"]

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, text=answers[len(asked) - 1])

    client = httpx.Client(transport=httpx.MockTransport(answer))
    new = update_announced(paths, client)
    assert new == len(load_announced(paths)) > 8
    assert update_announced(paths, client) == 0
    with pytest.raises(ValueError, match="no results"):
        update_announced(paths, client)
    assert asked == [URL] * 3 and len(load_announced(paths)) == new


def test_load_group_reads_the_saved_files(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    figures = _figures()
    quarter = Period("quarter", 2027, 1, SEP)
    assert load_group(paths, figures).find("AIRLINK", quarter, 6) is None
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=PAGE)))
    update_announced(paths, client)
    assert load_group(paths, figures).find("AIRLINK", quarter, 6) == Earned(2.58, None)

    sample = Path(__file__).resolve().parents[1] / "fixtures" / "research"
    report = json.loads(next(sample.glob("*.json")).read_text(encoding="utf-8"))
    entry = report["earnings"][0]
    report |= {"symbol": "AIRLINK", "research_date": "2026-12-16", "data_as_of": "2026-12-15"}
    report |= {"news": [], "analyst_views": []}
    report["earnings"] = [
        {**entry, "period": "1QFY27", "period_end": "2026-09-30", "eps_pkr": 2.58},
        {**entry, "period": "1QFY26", "period_end": "2025-09-30", "eps_pkr": 4.01},
    ]
    report["earnings"] = [{**e, "eps_yoy_pct": None} for e in report["earnings"]]
    folder = paths["root"] / "research"
    folder.mkdir(exist_ok=True)
    (folder / "AIRLINK_2026-12-16.json").write_text(json.dumps(report), encoding="utf-8")
    assert load_group(paths, figures).find("AIRLINK", quarter, 6) == Earned(2.58, 4.01)
