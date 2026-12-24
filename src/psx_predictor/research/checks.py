"""Compare the numbers of a research file with PSX and with each other.

The files themselves are never changed. A number can be right and still mislead, because PSX
publishes each result twice: for the company alone and for the whole group. So every number
gets a label that says which of the two it is.
"""

from __future__ import annotations

import re
from typing import Iterable, NamedTuple, Optional

from psx_predictor.companies.earnings import COMPANY, GROUP, placed
from psx_predictor.companies.group import same
from psx_predictor.research.facts import StockFacts, research_entries
from psx_predictor.research.schemas import ResearchReport

FITS = {
    GROUP: "Group",
    COMPANY: "Company alone",
    "both": "Group and company (equal)",
    "likely group": "Probably the group",
    "neither": "Fits neither",
    "unknown": "PSX has no number",
}
# Rounded inputs give ratios that differ a little.
RATIO_TOLERANCE = 0.03
UPSIDE_TOLERANCE = 1.0

_BELOW = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:below|under|discount)", re.IGNORECASE)


class PeriodCheck(NamedTuple):
    """One earnings-per-share number of a research file beside the two of PSX."""

    period: str
    research: float
    company: Optional[float]
    group: Optional[float]
    fits: str  # a key of FITS


def _fits(
    value: float, company: Optional[float], group: Optional[float], has_group: bool
) -> str:
    alone = company is not None and same(value, company, 0.02)
    whole = group is not None and same(value, group, 0.02)
    if alone and whole:
        return "both"
    if alone or whole:
        return GROUP if whole else COMPANY
    if group is None:
        # PSX lists the group only for some periods, so a gap there proves nothing.
        return "unknown" if company is None else "likely group" if has_group else "neither"
    return "neither"


def check_periods(report: ResearchReport, facts: StockFacts) -> list[PeriodCheck]:
    """Every period of the file, newest first, with the numbers PSX published for it.

    Numbers that came from a research file themselves are left out: they prove nothing.
    """
    books = facts.books

    def official(accounts: str, name: str, key: tuple[int, int]) -> Optional[float]:
        chosen = books.company if accounts == COMPANY else books.group
        return None if (name, key) in chosen.borrowed else getattr(chosen, name).get(key)

    out = []
    for entry in sorted(research_entries(report), key=lambda e: e.end, reverse=True):
        for name, key, eps in placed([entry], books.year_end):
            company, group = official(COMPANY, name, key), official(GROUP, name, key)
            fits = _fits(eps, company, group, bool(books.group.total or books.group.single))
            out.append(PeriodCheck(entry.label, eps, company, group, fits))
    return out


def _close(a: float, b: float, tolerance: float = RATIO_TOLERANCE) -> bool:
    return abs(a - b) <= max(tolerance * abs(b), 0.02)


def inner_warnings(report: ResearchReport, text: str = "") -> list[str]:
    """Numbers of the file that contradict each other. `text` is its readable report."""
    out = []
    f, rec = report.fundamentals, report.recommendation
    close = report.price_context.last_close_pkr
    if close and f.eps_ttm_pkr and f.eps_ttm_pkr > 0 and f.pe_ratio:
        right = close / f.eps_ttm_pkr
        if not _close(f.pe_ratio, right):
            out.append(
                f"P/E is given as {f.pe_ratio:g}, but the price of Rs {close:g} divided by "
                f"earnings of Rs {f.eps_ttm_pkr:g} is {right:.2f}."
            )
    if close and f.book_value_per_share_pkr and f.pb_ratio:
        right = close / f.book_value_per_share_pkr
        if not _close(f.pb_ratio, right):
            out.append(
                f"P/B is given as {f.pb_ratio:g}, but the price of Rs {close:g} divided by the "
                f"book value of Rs {f.book_value_per_share_pkr:g} is {right:.2f}."
            )
    if close and rec.fair_value_pkr:
        upside = (rec.fair_value_pkr / close - 1) * 100
        if rec.upside_pct is not None and abs(rec.upside_pct - upside) > UPSIDE_TOLERANCE:
            out.append(
                f"Upside is given as {rec.upside_pct:g}%, but the fair value of "
                f"Rs {rec.fair_value_pkr:g} is {upside:+.1f}% from the price of Rs {close:g}."
            )
        below = (1 - close / rec.fair_value_pkr) * 100
        words = " ".join([rec.rationale or "", *report.key_takeaways, text])
        wrong = [float(x) for x in _BELOW.findall(words) if abs(float(x) - upside) <= 0.6]
        if upside > 5 and wrong and abs(wrong[0] - below) > UPSIDE_TOLERANCE:
            out.append(
                f"The text says the price is {wrong[0]:g}% below the fair value. "
                f"It is {below:.1f}% below; the fair value is {upside:.1f}% above the price."
            )
    return out


def psx_warnings(report: ResearchReport, facts: StockFacts) -> list[str]:
    """Numbers of the file that do not match PSX."""
    out = []
    checks = check_periods(report, facts)
    odd = [c for c in checks if c.fits == "neither"]
    if odd:
        shown = "; ".join(
            f"{c.period} Rs {c.research:g} (PSX: "
            + ", ".join(
                f"{name} Rs {value:g}"
                for name, value in (("group", c.group), ("company alone", c.company))
                if value is not None
            )
            + ")"
            for c in odd[:4]
        )
        out.append(f"Earnings per share that fit neither set of accounts: {shown}.")
    # In periods that both list, one number can only be one of the two.
    used = {c.fits for c in checks if c.group is not None} & {GROUP, COMPANY}
    if len(used) == 2:
        out.append("Some periods use the group and others the company alone.")
    newest = report.fundamentals.latest_period_end
    if newest and facts.newest_period and facts.newest_period.end > newest:
        out.append(
            f"The company has published a newer result (to {facts.newest_period.end}) than the "
            f"one in this file (to {newest})."
        )
    elif report.fundamentals.eps_ttm_pkr is not None:
        yearly = report.fundamentals.eps_ttm_pkr
        known = [e.eps for e in facts.published.values() if e is not None]
        usual = [e.eps for e in (facts.earned_group, facts.earned_company) if e is not None]
        if known and not any(same(yearly, eps, 0.02) for eps in known + usual):
            out.append(
                f"Earnings of the last twelve months are given as Rs {yearly:g}, but PSX adds "
                "up to " + " or ".join(f"Rs {eps:g}" for eps in known) + "."
            )
    return out


def unchanged_warning(
    report: ResearchReport, earlier: Iterable[ResearchReport]
) -> Optional[str]:
    """A warning when the stance and the fair value were taken over from the file before."""
    before = max(
        (r for r in earlier if r.research_date < report.research_date),
        key=lambda r: r.research_date,
        default=None,
    )
    now = report.recommendation
    if before is None or now.fair_value_pkr is None:
        return None
    old = before.recommendation
    if (old.fair_value_pkr, old.stance) != (now.fair_value_pkr, now.stance):
        return None
    return (
        f"Fair value (Rs {now.fair_value_pkr:g}) and rating ({now.stance}) are the same as on "
        f"{before.research_date}, so they were probably not worked out again."
    )


def all_warnings(
    report: ResearchReport,
    earlier: Iterable[ResearchReport] = (),
    facts: Optional[StockFacts] = None,
    text: str = "",
) -> list[str]:
    """Everything a reader of this file should know about its numbers."""
    out = inner_warnings(report, text)
    if facts is not None:
        out += psx_warnings(report, facts)
    same_again = unchanged_warning(report, earlier)
    return out + ([same_again] if same_again else [])
