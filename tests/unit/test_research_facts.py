"""Official numbers, own fair value, Shariah ratios and the check of a research file."""

import datetime as dt
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.companies.earnings import COMPANY
from psx_predictor.companies.events import payouts_file
from psx_predictor.companies.figures import parse_figures, save_figures
from psx_predictor.companies.shariah import Ratio, load_shariah
from psx_predictor.config.loader import load_config
from psx_predictor.dashboard.components.research_view import earnings_table, one_time_lines
from psx_predictor.research.accounts import (
    AccountsFile,
    company_accounts,
    load_extra,
    one_time_items,
)
from psx_predictor.research.checks import (
    all_warnings,
    check_periods,
    inner_warnings,
    psx_warnings,
    unchanged_warning,
)
from psx_predictor.research.facts import (
    StockFacts,
    dividends_paid,
    load_facts,
    official_numbers,
    today_shares,
)
from psx_predictor.research.requests import build_prompt, prompt_body
from psx_predictor.research.schemas import (
    BalanceSheet,
    CashFlow,
    OneTimeItem,
    ResearchReport,
)
from psx_predictor.research.store import validate_research_data
from psx_predictor.research.valuation import (
    CAPITAL,
    OTHERS,
    OWN,
    Range,
    capital_value,
    earnings_levels,
    fair_value,
    market_multiples,
    own_multiples,
)
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "research" / "OGDC_2026-11-20.json"
COMPANY_PAGE = ROOT / "tests" / "fixtures" / "psx" / "dps_company_OGDC_financials.html"
TODAY = dt.date(2026, 12, 24)


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    """A data folder with prices, PSX figures and one research file of OGDC."""
    out = ensure_directories(tmp_path)
    days = pd.bdate_range(end="2026-12-23", periods=700).strftime("%Y-%m-%d")
    close = np.linspace(200.0, 280.0, len(days))
    prices = pd.DataFrame({"trade_date": days, "close": close, "split_ratio": 1.0})
    write_parquet_atomic(prices, out["processed_prices"] / "OGDC.parquet")
    save_figures(out, parse_figures(COMPANY_PAGE.read_text(), "OGDC"), TODAY)
    macro = pd.DataFrame({"session_date": ["2026-12-23"], "sbp_policy_rate": [12.0]})
    write_parquet_atomic(macro, out["processed_macro"] / "macro_daily.parquet")
    (tmp_path / "research").mkdir(exist_ok=True)
    shutil.copy(FIXTURE, tmp_path / "research" / FIXTURE.name)
    return out


@pytest.fixture
def facts(paths: dict[str, Path]) -> StockFacts:
    return load_facts(paths, TODAY)["OGDC"]


@pytest.fixture
def report() -> ResearchReport:
    return ResearchReport.model_validate(json.loads(FIXTURE.read_text()))


def _changed(report: ResearchReport, **sections: Any) -> ResearchReport:
    data = report.model_dump(mode="json")
    for name, values in sections.items():
        data[name] = {**data[name], **values} if isinstance(values, dict) else values
    return ResearchReport.model_validate(data)


# ------------------------------------------------------------------ official numbers


def test_facts_of_a_stock(facts: StockFacts) -> None:
    # 56.35 for the year, less 8.91 of the old first quarter, plus 13.60 of the new one.
    assert facts.accounts == COMPANY and facts.earned is not None
    assert facts.earned.eps == pytest.approx(61.04)
    assert facts.earned_group is None
    assert facts.price == 280.0 and facts.price_day == dt.date(2026, 12, 23)
    assert facts.price_to_earnings == pytest.approx(280 / 61.04)
    assert facts.price_to_book == pytest.approx(1.0)
    assert facts.return_on_book == pytest.approx(61.04 / 280)
    assert facts.newest is not None and facts.newest.eps == 13.60
    assert facts.years == [52.23, 48.59, 39.50, 56.35]
    assert facts.debt == 0.11
    # One stock is no market to compare with, but the other two ways work.
    assert facts.fair is not None and list(facts.fair.ways) == [OWN, CAPITAL]
    text = official_numbers([facts])
    assert "### OGDC" in text and "company alone: Rs 61.04 (last four quarters" in text
    assert "group" not in text


def _item(end: str, eps: float, what: str = "Old tax given back", **more: Any) -> OneTimeItem:
    return OneTimeItem(period_end=dt.date.fromisoformat(end), eps_pkr=eps, what=what, **more)


def test_one_time_items_are_left_out(paths: dict[str, Path], report: ResearchReport) -> None:
    before = load_facts(paths, TODAY)["OGDC"]
    gain = _item("2026-06-30", 11.8, source_url="https://example.com/a")
    items = [gain, _item("2025-09-30", -2)]
    file = AccountsFile(symbol="OGDC", checked_on=TODAY, one_time_items=items)
    folder = paths["root"] / "research" / "accounts"
    folder.mkdir()
    (folder / "OGDC.json").write_text(file.model_dump_json())
    f = load_facts(paths, TODAY)["OGDC"]
    # The gain falls into the last four quarters, the loss of the quarter before them does not.
    assert f.earned is not None and f.earned.eps == pytest.approx(61.04 - 11.8)
    assert f.years == [52.23, 48.59, 39.50, pytest.approx(56.35 - 11.8 + 2)]
    published = f.published[COMPANY]
    assert published is not None and published.eps == pytest.approx(61.04)
    assert f.books.company.total == before.books.company.total
    assert f.fair is not None and before.fair is not None
    assert f.fair.value.middle < before.fair.value.middle
    # The newest quarter had none, but the loss a year before made its growth look better.
    assert before.newest_change == (13.60, 8.91)
    assert f.newest_change == (13.60, pytest.approx(10.91))

    text = official_numbers([f])
    assert "company alone: Rs 61.04" in text
    assert "quarter to 2026-06-30: Rs +11.8 per share. Old tax given back" in text
    row = earnings_table(f).iloc[0]
    assert row["Earnings per share"] == 61.04
    assert row["Without one-time items"] == pytest.approx(49.24)
    assert row["Price / earnings"] == pytest.approx(280 / 49.24)
    assert "Without one-time items" not in earnings_table(before)
    lines = one_time_lines(f)
    assert lines[0].startswith("**Rs +11.80 per share** in the quarter to 30 Jun 2026: Old tax")
    assert "https://example.com/a" in lines[0] and "source" not in lines[1]
    # A research file may give the published number or the one without these items.
    for eps, warns in ((61.04, False), (49.24, False), (55.0, True)):
        said = _changed(
            report, fundamentals={"eps_ttm_pkr": eps, "latest_period_end": "2026-09-30"}
        )
        assert any("twelve months" in w for w in psx_warnings(said, f)) is warns


def test_one_time_items_of_one_set_of_accounts(facts: StockFacts) -> None:
    items = [("Group", dt.date(2026, 6, 30), 5.0), (None, dt.date(2024, 9, 30), 1.0)]
    company = facts.books.without(items).company
    assert company.total[(2026, 4)] == 56.35
    assert company.total[(2025, 4)] == pytest.approx(39.50 - 1.0)


def test_the_newest_file_decides_for_each_year(report: ResearchReport) -> None:
    old, new = _item("2025-06-30", 3), _item("2026-03-31", 9, "Refund")
    earlier = _changed(report, one_time_items=[old.model_dump(mode="json"), new.model_dump()])
    # The same refund, dated by another quarter of that year, replaces the older entry.
    again = _item("2026-06-30", 9.5, "Tax refund")
    extra = AccountsFile(symbol="OGDC", checked_on=TODAY, one_time_items=[again])
    assert one_time_items([earlier], extra, 6) == [old, again]
    assert one_time_items([earlier], None, 6) == [old, new]


def test_no_facts_without_prices_or_figures(tmp_path: Path) -> None:
    assert load_facts(ensure_directories(tmp_path), TODAY) == {}


def test_dividends_from_both_lists_are_counted_once(paths: dict[str, Path]) -> None:
    actions = pd.DataFrame(
        [
            ["OGDC", "2025-11-01", "dividend", 9.0, 100.0, "yahoo"],
            ["OGDC", "2026-05-10", "dividend", 3.0, 100.0, "yahoo"],
            ["OGDC", "2026-08-05", "dividend", 2.0, 100.0, "yahoo"],
            ["OGDC", "2026-08-20", "split", 2.0, 100.0, "yahoo"],
        ],
        columns=["symbol", "ex_date", "kind", "value", "basis", "source"],
    )
    write_parquet_atomic(actions, paths["processed_corporate_actions"] / "actions.parquet")
    rows = [
        ["OGDC", "OGDC", "2026-05-10", 30.0, None, None, "2026-05-10T10:00:00+05:00"],
        ["OGDC", "OGDC", "2026-08-03", 20.0, None, None, "2026-08-03T10:00:00+05:00"],
        ["OGDC", "OGDC", "2026-11-10", 40.0, None, None, "2026-11-10T10:00:00+05:00"],
        ["OGDC", "OGDC", "2026-12-30", 50.0, None, None, "2026-12-20T10:00:00+05:00"],
    ]
    columns = ["symbol", "company", "ex_date", "dividend_pct", "bonus_pct", "right_pct"]
    write_parquet_atomic(pd.DataFrame(rows, columns=[*columns, "last_seen"]), payouts_file(paths))
    year = TODAY - dt.timedelta(days=365)
    # May and August are in both lists (Yahoo's day can be a little off). November is only a
    # percentage: 40 percent of the face value of Rs 10, which May gives away.
    assert dividends_paid(paths, year, TODAY) == {"OGDC": 9.0}


def test_closes_in_todays_shares_keep_dividends() -> None:
    prices = pd.DataFrame(
        {
            "trade_date": ["2026-01-01", "2026-01-02", "2026-01-05"],
            "close": [100.0, 51.0, 52.0],
            "split_ratio": [1.0, 2.0, 1.0],
        }
    )
    closes, splits = today_shares(prices)
    assert closes.tolist() == [50.0, 51.0, 52.0]
    assert splits.values.tolist() == [[dt.date(2026, 1, 2), 2.0]]


# ------------------------------------------------------------------ fair value


def test_earnings_levels() -> None:
    assert earnings_levels(10.0, [99.0, 4.0, 6.0, 8.0]) == Range(6.0, 8.0, 10.0)
    assert earnings_levels(5.0, []) == Range(5.0, 5.0, 5.0)


def test_own_multiples_only_know_published_years() -> None:
    days = pd.bdate_range("2024-01-01", "2025-12-31")
    closes = pd.Series(100.0, index=days)
    yearly = {pd.Timestamp("2023-06-30"): 10.0, pd.Timestamp("2025-06-30"): 20.0}
    ratio = own_multiples(closes, yearly)
    # The result of June 2025 is known from the end of October only.
    assert ratio is not None and ratio.middle == 10.0 and ratio.low == 10.0
    assert own_multiples(closes, {pd.Timestamp("2023-06-30"): -1.0}) is None
    assert own_multiples(closes, {}) is None


def test_market_multiples_leave_out_losses_and_very_high_prices() -> None:
    ratio = market_multiples([*range(1, 12), None, -5.0, 200.0])
    assert ratio is not None and ratio.middle == 6.0
    assert market_multiples([5.0] * 9) is None


def test_capital_is_worth_its_book_value_at_the_asked_return() -> None:
    # 12 percent policy rate plus 6 percent: earning 18 on 100 is worth 100.
    assert capital_value(100.0, Range(18, 18, 18), 12.0).middle == pytest.approx(100.0)
    better = capital_value(100.0, Range(20, 25, 30), 12.0)
    assert better.low < better.middle < better.high and better.middle > 100


def test_fair_value_needs_two_ways() -> None:
    own, market = Range(4, 5, 6), Range(3, 5, 7)
    eps = Range(8, 9, 10)
    fair = fair_value(10.0, [8.0], own, eps, market, None, None, None)
    assert fair is not None and list(fair.ways) == [OWN, OTHERS]
    assert fair.value == Range(28.0, 45.0, 65.0)
    assert [fair.verdict(p) for p in (20, 45, 80)] == ["below", "inside", "above"]
    assert fair.against(30.0) == pytest.approx(0.5)
    assert not fair.is_weak
    assert fair_value(10.0, [], own, eps, None, None, None, None) is None
    assert fair_value(None, [], own, eps, market, None, None, None) is None


def test_fair_value_after_losses_is_weak() -> None:
    fair = fair_value(10.0, [-20.0, 4.0], None, None, Range(3, 5, 7), 50.0, None, 12.0)
    assert fair is not None and fair.is_weak
    assert "lost money" in fair.notes[0]


# ------------------------------------------------------------------ Shariah


def test_the_screening_list_covers_every_followed_stock() -> None:
    screen = load_shariah()
    followed = {s.symbol for s in load_config().get_enabled_stocks()}
    assert followed == set(screen.ratios)
    assert screen.debt("PSO") == 27.9 and screen.debt("MEBL") is None
    past = {s for s, rows in screen.ratios.items() if any(r.state == "over" for r in rows)}
    assert past == {"HUBC", "SNGP"} and past <= set(screen.remarks)
    assert screen.warning(dt.date(2026, 12, 24)) is None
    assert "PSX publishes a new one" in str(screen.warning(dt.date(2027, 8, 1)))


@pytest.mark.parametrize(
    ("key", "value", "limit", "state"),
    [
        ("debt", 10.0, 33.0, "fine"),
        ("debt", 30.0, 33.0, "near"),
        ("debt", 33.0, 33.0, "over"),
        ("illiquid", 26.0, 25.0, "fine"),
        ("illiquid", 24.0, 25.0, "over"),
    ],
)
def test_ratio_states(key: str, value: float, limit: float, state: str) -> None:
    assert Ratio(key, value, limit).state == state


# ------------------------------------------------------------------ balance sheet and cash


def test_accounts_come_from_the_newest_source(
    tmp_path: Path, report: ResearchReport, facts: StockFacts
) -> None:
    file = AccountsFile(
        symbol="OGDC",
        checked_on=TODAY,
        balance_sheet=BalanceSheet(
            period_end=dt.date(2026, 9, 30),
            total_assets_pkr_bn=200.0,
            interest_bearing_debt_pkr_bn=30.0,
            islamic_financing_pkr_bn=20.0,
            overdue_energy_receivables_pkr_bn=50.0,
        ),
        cash_flow=[
            CashFlow(
                period="FY25",
                period_end=dt.date(2025, 6, 30),
                operating_cash_flow_pkr_bn=5.0,
                net_income_pkr_bn=10.0,
            ),
            CashFlow(
                period="FY26",
                period_end=dt.date(2026, 6, 30),
                operating_cash_flow_pkr_bn=9.0,
                net_income_pkr_bn=10.0,
            ),
        ],
    )
    folder = tmp_path / "accounts"
    folder.mkdir()
    (folder / "OGDC.json").write_text(file.model_dump_json())
    (folder / "PPL.json").write_text(file.model_dump_json())  # about another stock
    (folder / "PSO.json").write_text("{broken")
    extra = load_extra(tmp_path)
    assert list(extra) == ["OGDC"]
    money = company_accounts([report], extra["OGDC"])
    assert money.debt_to_assets == 25.0 and money.interest_share == 15.0
    assert money.overdue_share == 25.0
    one = file.balance_sheet.model_copy(update={"islamic_financing_pkr_bn": None})
    assert money._replace(balance=one).debt_to_assets is None  # half of it would mislead
    mixed = money._replace(balance=one.model_copy(update={"debt_split_known": False}))
    assert mixed.debt_to_assets == 15.0 and mixed.interest_share is None
    assert money.cash_share == pytest.approx(0.7)
    assert [c.period for c in money.cash] == ["FY26", "FY25"]
    stock = replace(facts, money=money)
    assert stock.cash_for_profit == pytest.approx(0.7)
    assert replace(stock, sector="Commercial Banks").cash_for_profit is None
    nothing = company_accounts([report])
    assert nothing.balance is None and nothing.debt_to_assets is None
    assert nothing.cash_share is None


def test_schema_1_1_is_read_and_1_0_stays_valid() -> None:
    data = json.loads(FIXTURE.read_text())
    old, errors, warnings = validate_research_data(data)
    assert old is not None and not errors and not any("schema_version" in w for w in warnings)
    data |= {
        "schema_version": "1.1",
        "accounts": "GROUP",
        "balance_sheet": {"total_assets_pkr_bn": 10.0},
        "cash_flow": [{"period": "FY26"}],
    }
    new, errors, warnings = validate_research_data(data)
    assert new is not None and new.accounts == "GROUP" and not errors
    assert not any("schema_version" in w or "Unknown" in w for w in warnings)


# ------------------------------------------------------------------ check of a research file


def test_a_number_that_fits_neither_account_is_reported(
    report: ResearchReport, facts: StockFacts
) -> None:
    # The test file says 9.30 for a quarter in which PSX says 13.60.
    (only,) = check_periods(report, facts)
    assert (only.period, only.company, only.group, only.fits) == ("1QFY27", 13.6, None, "neither")
    text = " ".join(psx_warnings(report, facts))
    assert "1QFY27 Rs 9.3 (PSX: company alone Rs 13.6)" in text
    assert "Rs 38, but PSX adds up to Rs 61.04" in text

    entry = {**report.model_dump(mode="json")["earnings"][0], "eps_pkr": 13.6}
    good = _changed(report, earnings=[entry], fundamentals={"eps_ttm_pkr": 61.0})
    assert check_periods(good, facts)[0].fits == COMPANY
    assert psx_warnings(good, facts) == []


def test_a_newer_result_is_reported(report: ResearchReport, facts: StockFacts) -> None:
    old = _changed(report, fundamentals={"latest_period_end": "2026-06-30"})
    assert any("newer result (to 2026-09-30)" in w for w in psx_warnings(old, facts))


def test_upside_is_not_the_discount(report: ResearchReport) -> None:
    assert inner_warnings(report) == []
    text = "The share trades 20% below its fair value."
    (warning,) = inner_warnings(report, text)
    assert "It is 16.7% below; the fair value is 20.0% above" in warning
    assert inner_warnings(report, "It trades 16.7% below its fair value.") == []
    assert (
        "Upside is given as 35%"
        in inner_warnings(_changed(report, recommendation={"upside_pct": 35.0}))[0]
    )


def test_ratios_must_fit_the_price(report: ResearchReport) -> None:
    wrong = _changed(report, fundamentals={"pe_ratio": 9.0, "pb_ratio": 2.0})
    pe, pb = inner_warnings(wrong)
    assert "is 6.58" in pe and "is 0.89" in pb


def test_a_copied_fair_value_is_reported(report: ResearchReport) -> None:
    data = report.model_dump(mode="json")
    later = ResearchReport.model_validate({**data, "research_date": "2026-12-16"})
    assert "same as on 2026-11-20" in str(unchanged_warning(later, [later, report]))
    assert unchanged_warning(report, [later, report]) is None
    moved = _changed(later, recommendation={"fair_value_pkr": 310.0, "upside_pct": 24.0})
    assert unchanged_warning(moved, [report]) is None
    assert all_warnings(later, [report])[-1].startswith("Fair value (Rs 300)")


def test_validate_prints_the_check(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PSX_DATA_DIR", str(paths["root"]))
    res = CliRunner().invoke(app, ["research", "validate"], env={"COLUMNS": "300"})
    assert res.exit_code == 0, res.output
    assert "fit neither set of accounts" in res.output


# ------------------------------------------------------------------ prompt


def test_the_prompt_brings_the_official_numbers(facts: StockFacts) -> None:
    text = build_prompt("research", ["OGDC"], "Look at gas", numbers=official_numbers([facts]))
    assert text.index("## Official numbers") < text.index("## Extra instructions")
    assert "Rs 61.04" in text
    assert "## Official numbers" not in build_prompt("research", ["OGDC"])


def test_the_prompt_asks_for_every_field_of_the_schema() -> None:
    body = prompt_body("research")
    block = body.split("```json", 1)[1].split("```", 1)[0]
    asked = json.loads(block)
    fields = set(ResearchReport.model_fields)
    assert set(asked) == fields
    assert set(asked["balance_sheet"]) == set(BalanceSheet.model_fields)
    assert set(asked["cash_flow"][0]) == set(CashFlow.model_fields)
    assert set(asked["one_time_items"][0]) == set(OneTimeItem.model_fields)
    assert asked["schema_version"] == "1.1"
