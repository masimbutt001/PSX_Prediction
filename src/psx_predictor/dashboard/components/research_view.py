"""Table and chart helpers for the Research dashboard page."""

import datetime
from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from psx_predictor.companies.earnings import COMPANY, GROUP
from psx_predictor.companies.shariah import Ratio
from psx_predictor.research.accounts import Accounts
from psx_predictor.research.checks import FITS, PeriodCheck
from psx_predictor.research.facts import StockFacts
from psx_predictor.research.features import recency_weight
from psx_predictor.research.store import ResearchFile

SCORE_HISTORY_COLUMNS = [
    "overall_sentiment",
    "news_sentiment",
    "outlook_short_term",
    "outlook_medium_term",
]


def files_table(
    files: list[ResearchFile],
    video_keys: Optional[set[tuple[str, datetime.date]]] = None,
) -> pd.DataFrame:
    """One row per research file with headline scores, validation and video status."""
    rows = []
    for rf in files:
        has_video = (
            video_keys is not None
            and rf.research_date is not None
            and (rf.symbol, rf.research_date) in video_keys
        )
        rep = rf.report
        rows.append(
            {
                "Symbol": rf.symbol,
                "Research date": str(rf.research_date or "?"),
                "Stance": rep.recommendation.stance if rep else None,
                "Sentiment": rep.scores.overall_sentiment if rep else None,
                "Outlook 1-4w": rep.scores.outlook_short_term if rep else None,
                "Outlook 3-12m": rep.scores.outlook_medium_term if rep else None,
                "Risk": rep.scores.risk_score if rep else None,
                "Valuation": rep.scores.valuation_score if rep else None,
                "Confidence": rep.scores.confidence if rep else None,
                "Status": "OK" if rf.is_valid else "INVALID",
                "Video": "Yes" if has_video else "-",
                "File": rf.path.name,
            }
        )
    return pd.DataFrame(rows)


def overview_table(
    files: list[ResearchFile], today: Optional[datetime.date] = None
) -> pd.DataFrame:
    """Latest valid research per symbol, ranked by recency-weighted outlook."""
    today = today or datetime.date.today()
    latest: dict[str, ResearchFile] = {}
    for rf in files:
        if not rf.is_valid or rf.research_date is None:
            continue
        cur = latest.get(rf.symbol)
        if cur is None or (cur.research_date or datetime.date.min) < rf.research_date:
            latest[rf.symbol] = rf

    rows = []
    for sym, rf in latest.items():
        rep = rf.report
        assert rep is not None
        age = (today - rep.research_date).days
        weight = recency_weight(age, rep.scores.confidence)
        outlook = rep.scores.outlook_short_term or 0.0
        rows.append(
            {
                "Symbol": sym,
                "Research date": str(rep.research_date),
                "Age (days)": age,
                "Stance": rep.recommendation.stance,
                "Upside %": rep.recommendation.upside_pct,
                "Sentiment": rep.scores.overall_sentiment,
                "Outlook 1-4w": rep.scores.outlook_short_term,
                "Risk": rep.scores.risk_score,
                "Confidence": rep.scores.confidence,
                "Weighted outlook": round(outlook * weight, 3),
                "Stale": weight == 0.0 or age > 30,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Weighted outlook", ascending=False).reset_index(drop=True)
    return df


def score_history(files: list[ResearchFile]) -> pd.DataFrame:
    """Score time series for one symbol's valid research files, oldest first."""
    rows = []
    for rf in files:
        if not rf.is_valid or rf.report is None:
            continue
        s = rf.report.scores
        rows.append(
            {
                "research_date": pd.Timestamp(rf.report.research_date),
                **{c: getattr(s, c) for c in SCORE_HISTORY_COLUMNS},
                "risk_score": s.risk_score,
                "valuation_score": s.valuation_score,
                "fundamental_score": s.fundamental_score,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("research_date").reset_index(drop=True)
    return df


def create_score_history_chart(history: pd.DataFrame, symbol: str) -> go.Figure:
    """Line chart of sentiment and outlook scores (-1..1) across research dates."""
    fig = go.Figure()
    labels = {
        "overall_sentiment": "Overall sentiment",
        "news_sentiment": "News sentiment",
        "outlook_short_term": "Outlook 1-4 weeks",
        "outlook_medium_term": "Outlook 3-12 months",
    }
    for col, label in labels.items():
        if col in history.columns:
            fig.add_trace(
                go.Scatter(
                    x=history["research_date"],
                    y=history[col],
                    mode="lines+markers",
                    name=label,
                )
            )
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"{symbol} research scores over time",
        yaxis={"range": [-1.05, 1.05], "title": "Score (-1 to 1)"},
        xaxis={"title": "Research date"},
        height=380,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "y": -0.25},
    )
    return fig


def earnings_table(facts: StockFacts) -> pd.DataFrame:
    """Twelve months of earnings for the group and for the company alone, with the ratios."""
    rows = []
    usual = {GROUP: facts.earned_group, COMPANY: facts.earned_company}
    for name, earned in facts.published.items():
        without = usual[name]
        if earned is None or without is None:
            continue
        extra = {"Without one-time items": without.eps} if facts.one_time else {}
        rows.append(
            {
                "Accounts": "Group" if name == GROUP else "Company alone",
                "Earnings per share": earned.eps,
                **extra,
                "Price / earnings": facts.price / without.eps if without.eps > 0 else None,
                "Covers": f"{earned.kind.capitalize()} to {earned.end:%d %b %Y}",
                "Source": "PSX and research" if earned.from_research else "PSX",
            }
        )
    return pd.DataFrame(rows)


def one_time_lines(facts: StockFacts) -> list[str]:
    """Each one-time item as a line of text, newest first."""
    out = []
    for item in reversed(facts.one_time):
        whose = {"GROUP": ", group", "COMPANY": ", company alone"}.get(item.accounts or "", "")
        url = item.source_url or ""
        source = f" ([source]({url}))" if url.startswith("https://") else ""
        out.append(
            f"**Rs {item.eps_pkr:+,.2f} per share** in the quarter to "
            f"{item.period_end:%d %b %Y}{whose}: {item.what}{source}"
        )
    return out


def periods_table(checks: list[PeriodCheck]) -> pd.DataFrame:
    """The earnings per share of a research file beside both numbers of PSX."""
    return pd.DataFrame(
        [
            {
                "Period": c.period,
                "Research": c.research,
                "PSX group": c.group,
                "PSX company alone": c.company,
                "The research number is": FITS[c.fits],
            }
            for c in checks
        ]
    )


def fair_value_table(facts: StockFacts) -> pd.DataFrame:
    """Each way to a fair value and their average, in rupees per share."""
    if facts.fair is None:
        return pd.DataFrame()
    ways = {**facts.fair.ways, "Average": facts.fair.value}
    return pd.DataFrame(
        [{"Way": k, "Low": v.low, "Middle": v.middle, "High": v.high} for k, v in ways.items()]
    )


def shariah_table(ratios: list[Ratio]) -> pd.DataFrame:
    """The screening ratios with their limits."""
    states = {"fine": "Fine", "near": "Close to the limit", "over": "Past the limit"}
    return pd.DataFrame(
        [
            {
                "Ratio": r.name,
                "Percent": r.value,
                "Limit": f"{'at least' if r.is_minimum else 'below'} {r.limit:g}",
                "State": states[r.state],
            }
            for r in ratios
        ]
    )


def cash_table(money: Accounts) -> pd.DataFrame:
    """Cash from the business beside the profit, newest year first."""
    return pd.DataFrame(
        [
            {
                "Period": c.period or str(c.period_end or "?"),
                "Profit": c.net_income_pkr_bn,
                "Cash from the business": c.operating_cash_flow_pkr_bn,
                "Spent on plants and equipment": c.capital_expenditure_pkr_bn,
                "Dividends paid": c.dividends_paid_pkr_bn,
            }
            for c in money.cash
        ]
    )
