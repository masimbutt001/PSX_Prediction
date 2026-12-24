"""Earnings of the last twelve months, worked out from years and quarters."""

import datetime as dt
from typing import Any

import pandas as pd
import pytest

from psx_predictor.companies.earnings import (
    COMPANY,
    GROUP,
    Earnings,
    Entry,
    accounts_of,
    read_books,
    restated,
)
from psx_predictor.companies.figures import COLUMNS
from psx_predictor.companies.group import GroupEarnings, parse_announced

SEP = dt.date(2026, 9, 30)
ENDS = {(2026, 1): dt.date(2025, 9, 30), (2026, 4): dt.date(2026, 6, 30), (2027, 1): SEP}


def _figures(*rows: tuple[Any, ...]) -> pd.DataFrame:
    """Rows of (kind, year, quarter, eps, profit) for the stock ABC."""
    return pd.DataFrame(
        [["ABC", k, y, q, None, profit, eps, "2026-12-24"] for k, y, q, eps, profit in rows],
        columns=COLUMNS,
    )


def _group(figures: pd.DataFrame, *rows: tuple[str, str, float]) -> GroupEarnings:
    """The PSX results list with rows of (period, scope, eps)."""
    body = "".join(
        f"<tr><td>ABC Limited</td><td>10:00</td><td>{period}</td><td>-</td><td>1 ({scope})</td>"
        f"<td>1 ({scope})</td><td>{eps}</td><td>-</td><td>-</td></tr>"
        for period, scope, eps in rows
    )
    page = f'<table><tr><th colspan="9"><h4>Oct 28, 2026</h4></th></tr>{body}</table>'
    return GroupEarnings(parse_announced(page), figures, {"ABC": {"abc"}})


def test_last_four_quarters_follow_from_a_year_and_two_quarters() -> None:
    e = Earnings(single={(2026, 1): 4.0, (2027, 1): 5.0}, total={(2026, 4): 20.0})
    e.solve()
    last = e.last_year(ENDS)
    assert last is not None
    assert (last.eps, last.end, last.kind) == (21.0, SEP, "last four quarters")
    assert not last.from_research


def test_a_missing_quarter_falls_back_to_the_full_year() -> None:
    e = Earnings(single={(2027, 1): 5.0}, total={(2026, 4): 20.0})
    e.solve()
    last = e.last_year(ENDS)
    assert last is not None and (last.eps, last.kind) == (20.0, "last full year")
    # A research file knows the quarter: the sum is complete, and says so.
    e.borrow("single", (2026, 1), 4.0)
    last = e.last_year(ENDS)
    assert last is not None and (last.eps, last.from_research) == (21.0, True)
    # A number of PSX is never replaced.
    e.borrow("total", (2026, 4), 99.0)
    assert e.total[(2026, 4)] == 20.0
    assert Earnings().last_year(ENDS) is None


def test_the_quarters_of_a_year_are_worked_out_both_ways() -> None:
    e = Earnings(single={(2026, 1): 1.0, (2026, 4): 4.0}, total={(2026, 2): 3.0, (2026, 4): 10.0})
    e.solve()
    assert e.single[(2026, 2)] == 2.0 and e.total[(2026, 3)] == 6.0 and e.single[(2026, 3)] == 3.0


FIGURES = _figures(
    ("year", 2026, 4, 9.0, 900.0),
    ("quarter", 2026, 1, 2.0, 200.0),
    ("quarter", 2027, 1, 3.0, 300.0),
)


def test_books_use_the_group_when_its_quarters_are_known() -> None:
    group = _group(
        FIGURES,
        ("30/06/2026(YR)", "CS", 15.0),
        ("30/06/2026(YR)", "UCS", 9.0),
        ("30/09/2026(IQ)", "CS", 5.0),
        ("30/09/2026(IQ)", "UCS", 3.0),
    )
    books = read_books("ABC", FIGURES, group, 6)
    accounts, last = books.chosen()
    # The group's quarter of a year before is not known, so its full year counts.
    assert accounts == GROUP and last is not None
    assert (last.eps, last.kind) == (15.0, "last full year")
    research = [
        Entry("1QFY27", SEP, 5.0),
        Entry("FY26", dt.date(2026, 6, 30), 15.0),
        Entry("1QFY26", dt.date(2025, 9, 30), 4.0),
    ]
    books = read_books("ABC", FIGURES, group, 6, [research])
    assert books.research_accounts == GROUP
    accounts, last = books.chosen()
    assert accounts == GROUP and last is not None
    assert (last.eps, last.kind, last.from_research) == (16.0, "last four quarters", True)
    alone = books.company.last_year(books.ends)
    assert alone is not None and alone.eps == 10.0 and not alone.from_research


def test_books_without_a_group_use_the_company() -> None:
    books = read_books("ABC", FIGURES, _group(FIGURES), 6)
    accounts, last = books.chosen()
    assert accounts == COMPANY and last is not None and last.eps == 10.0


def test_research_that_fits_neither_is_not_used() -> None:
    company = Earnings(single={(2027, 1): 3.0})
    group = Earnings(single={(2027, 1): 5.0})
    odd = [Entry("1QFY27", SEP, 7.7)]
    assert accounts_of(odd, company, group, 6) is None
    assert accounts_of([Entry("1QFY27", SEP, 3.0)], company, group, 6) == COMPANY
    books = read_books("ABC", FIGURES, _group(FIGURES), 6, [[Entry("4QFY26", ENDS[2026, 4], 1.0)]])
    assert not books.company.borrowed


def test_earnings_before_a_split_are_put_in_todays_shares() -> None:
    # Five shares for one in October 2025. PSX restated 2025 but not 2024.
    own = _figures(
        ("year", 2024, 4, 50.0, 1000.0),
        ("year", 2025, 4, 12.0, 1200.0),
        ("quarter", 2027, 1, 3.0, 300.0),
    )
    splits = pd.DataFrame({"date": [dt.date(2025, 10, 1)], "ratio": [5.0]})
    ends = {
        (2024, 4): dt.date(2024, 6, 30),
        (2025, 4): dt.date(2025, 6, 30),
        (2027, 1): SEP,
    }
    assert restated(own, splits, ends).tolist() == pytest.approx([10.0, 12.0, 3.0])
    assert restated(own, splits.iloc[:0], ends).tolist() == [50.0, 12.0, 3.0]
