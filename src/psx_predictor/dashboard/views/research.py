"""Research: stock research files from data/research/ beside the forecasts."""

import json

import pandas as pd
import streamlit as st

from psx_predictor.companies.shariah import load_shariah
from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import (
    helped,
    inline_help,
    section_title,
)
from psx_predictor.dashboard.components.research_view import (
    cash_table,
    create_score_history_chart,
    earnings_table,
    fair_value_table,
    files_table,
    one_time_lines,
    overview_table,
    periods_table,
    score_history,
    shariah_table,
)
from psx_predictor.dashboard.components.ui import disclaimer, page_header
from psx_predictor.dashboard.theme import style_figure
from psx_predictor.predictions.registry import PredictionRegistry
from psx_predictor.research.checks import all_warnings, check_periods
from psx_predictor.research.facts import StockFacts
from psx_predictor.research.features import research_context_for_date
from psx_predictor.research.links import lasting_url, link_note, load_links
from psx_predictor.research.schemas import ResearchReport
from psx_predictor.research.store import ResearchStore
from psx_predictor.research.videos import find_research_video, list_research_videos

page_header(
    "Stock research",
    "Research files in data/research/, written with the Antigravity research prompt in "
    "docs/research/.",
)

cfg = state.get_config()
paths = state.get_paths()
store = ResearchStore(research_dir=paths["root"] / "research")
all_files = store.scan()
all_videos = list_research_videos(store.research_dir)
video_keys = {v.key for v in all_videos}

if not all_files:
    st.info(
        f"No research files yet in `{store.research_dir}`. Ask for research on the Requests page."
    )
    st.page_link("views/requests.py", label="Request research", icon=":material/assignment_add:")
    st.stop()

# ---- Overview across all stocks ----
section_title("Latest research across stocks", "rs_overview", level=3)
st.caption(
    "Ranked by short-term outlook × recency weight × confidence. "
    "Research older than 30 days is marked stale."
)
overview = overview_table(all_files)
if overview.empty:
    st.warning("No valid research files. See the validation details below.")
else:
    st.dataframe(overview, width="stretch", hide_index=True)

invalid = [f for f in all_files if not f.is_valid]
if invalid:
    with st.expander(f"⚠️ {len(invalid)} invalid file(s)"):
        for rf in invalid:
            st.markdown(f"**{rf.path.name}**")
            for err in rf.errors:
                st.markdown(f"- {err}")

st.divider()

# ---- One stock ----
researched = sorted({f.symbol for f in all_files})
config_symbols = [s.symbol for s in cfg.stocks]
options = researched + [s for s in config_symbols if s not in researched]
current = state.selected_symbol()
symbol = st.selectbox("Stock", options, index=options.index(current) if current in options else 0)
state.select_symbol(symbol)

sym_files = [f for f in all_files if f.symbol == symbol]
facts = state.stock_facts().get(symbol)


def show_fair_value(f: StockFacts) -> None:
    section_title("Fair value from our own calculation", "rs_fair")
    if f.fair is None:
        st.info("There are too few numbers for a fair value.")
        return
    low, middle, high = f.fair.value
    c = st.columns(4)
    c[0].metric("Price", f"{f.price:,.2f}", help=f"Close of {f.price_day:%d %b %Y}")
    c[1].metric("Low", f"{low:,.2f}")
    c[2].metric("Middle", f"{middle:,.2f}", f"{f.fair.against(f.price):+.0%} from the price")
    c[3].metric("High", f"{high:,.2f}")
    st.markdown(
        {
            "below": "The price is **below the range**.",
            "inside": "The price is **inside the range**.",
            "above": "The price is **above the range**: buyers expect earnings to grow.",
        }[f.fair.verdict(f.price)]
    )
    if f.fair.is_weak:
        st.warning("This fair value says little. " + " ".join(f.fair.notes))
    st.dataframe(
        fair_value_table(f).style.format(precision=2, thousands=","),
        width="stretch",
        hide_index=True,
    )


def show_official(f: StockFacts) -> None:
    section_title("Numbers from PSX", "rs_official")
    st.dataframe(
        earnings_table(f).style.format(precision=2, thousands=",", na_rep="—"),
        width="stretch",
        hide_index=True,
        placeholder="—",
    )
    if f.one_time:
        st.markdown(
            "**One-time items, left out of the fair value and the ranking**\n\n"
            + "\n".join(f"- {line}" for line in one_time_lines(f))
        )
    c = st.columns(4)
    c[0].metric("Price / book value", f"{f.price_to_book:.2f}" if f.price_to_book else "—")
    c[1].metric("Return on book value", f"{f.return_on_book:.0%}" if f.return_on_book else "—")
    c[2].metric("Dividends, 12 months", f"Rs {f.dividends:,.2f}")
    c[3].metric("Dividend yield", f"{f.dividend_yield:.1%}")
    name = "the whole group" if f.accounts == "Group" else "the company alone"
    note = f" {f.newest.note.text}" if f.newest else ""
    st.caption(
        f"Fair value and ranking use the earnings of {name}. The book value comes from the "
        f"newest research file.{note}"
    )


def show_shariah(f: StockFacts) -> None:
    section_title("Shariah screening", "rs_shariah")
    screen = load_shariah()
    if not f.shariah:
        st.info(f"{f.symbol} is not in the list of {screen.published:%d %b %Y}.")
        return
    st.dataframe(
        shariah_table(f.shariah).style.format({"Percent": "{:.2f}"}),
        width="stretch",
        hide_index=True,
    )
    remark = screen.remarks.get(f.symbol)
    if remark:
        st.info(remark)
    st.caption(
        f"{f.symbol} is Shariah-compliant in the PSX list in force since "
        f"{screen.in_force:%d %b %Y}, which uses the accounts to {screen.accounts_to:%d %b %Y} "
        f"([notice {screen.notice}]({screen.source}))."
    )


def show_cash(f: StockFacts) -> None:
    section_title("Cash and debt", "rs_cash")
    money = f.money
    if money is None or (money.balance is None and not money.cash):
        st.info("Not collected yet. New research files bring these numbers.")
        return
    c = st.columns(4)
    share = f.cash_for_profit
    c[0].metric("Cash per rupee of profit", f"Rs {share:.2f}" if share is not None else "—")
    for column, label, value in (
        (c[1], "All debt / assets", money.debt_to_assets),
        (c[2], "Interest-bearing part", money.interest_share),
        (c[3], "Overdue energy bills / assets", money.overdue_share),
    ):
        column.metric(label, f"{value:.1f}%" if value is not None else "—")
    if money.cash:
        st.dataframe(cash_table(money), width="stretch", hide_index=True, placeholder="—")
    end = money.balance.period_end if money.balance else None
    st.caption("Billion rupees." + (f" Balance sheet of {end:%d %b %Y}." if end else ""))
    if money.gaps:
        with st.expander("What the accounts do not say"):
            st.markdown("\n".join(f"- {gap}" for gap in money.gaps))


def show_check(f: StockFacts, report: ResearchReport) -> None:
    section_title("This research file against PSX", "rs_check")
    checks = check_periods(report, f)
    if not checks:
        st.info("The file lists no earnings per share.")
        return
    st.dataframe(periods_table(checks), width="stretch", hide_index=True, placeholder="—")


def show_facts(f: StockFacts, report: ResearchReport | None = None) -> None:
    names = ["Fair value", "Numbers from PSX", "Shariah", "Cash and debt"]
    tabs = st.tabs([*names, "Check of this file"] if report else names)
    for i, show in enumerate((show_fair_value, show_official, show_shariah, show_cash)):
        with tabs[i]:
            show(f)
    if report is not None:
        with tabs[-1]:
            show_check(f, report)


if not sym_files:
    st.info(f"No research for {symbol} yet.")
    if facts is not None:
        show_facts(facts)
    disclaimer()
    st.stop()

inline_help(f"{len(sym_files)} research file(s) for {symbol}", "rs_files")
st.dataframe(files_table(sym_files, video_keys), width="stretch", hide_index=True)

history = score_history(sym_files)
if len(history) >= 2:
    with helped("rs_history"):
        st.plotly_chart(
            style_figure(create_score_history_chart(history, symbol), height=360),
            width="stretch",
        )

date_labels = [str(f.research_date or f.path.stem) for f in sym_files]
chosen_label = st.selectbox("Research date", date_labels, index=0)
rf = sym_files[date_labels.index(chosen_label)]

if not rf.is_valid or rf.report is None:
    st.error(f"{rf.path.name} is invalid and is not used.")
    for err in rf.errors:
        st.markdown(f"- {err}")
    md = rf.read_markdown()
    if md:
        st.markdown(md)
    st.stop()

rep = rf.report
assert rep is not None
s = rep.scores
rec = rep.recommendation

st.subheader(f"{rep.symbol} · {rep.company_name or ''}")
st.caption(
    f"Research date {rep.research_date} · data as of {rep.data_as_of or '?'} · "
    f"by {rep.generated_by or '?'}"
)

with helped("rs_metrics"):
    m = st.columns(6)
m[0].metric("Stance", rec.stance or "-")
m[1].metric("Fair value (PKR)", f"{rec.fair_value_pkr:,.2f}" if rec.fair_value_pkr else "-")
m[2].metric("Upside", f"{rec.upside_pct:.1f}%" if rec.upside_pct is not None else "-")
m[3].metric("Sentiment", f"{s.overall_sentiment:+.2f}" if s.overall_sentiment is not None else "-")
m[4].metric("Risk", f"{s.risk_score:.0f}/100" if s.risk_score is not None else "-")
m[5].metric("Confidence", f"{s.confidence:.0%}" if s.confidence is not None else "-")

earlier = [f.report for f in sym_files if f.is_valid and f.report is not None]
problems = all_warnings(rep, earlier, facts, rf.read_markdown() or "")
if problems:
    st.warning("**Read this file with care:**\n" + "\n".join(f"- {p}" for p in problems))
if facts is not None:
    show_facts(facts, rep)

video = find_research_video(store.research_dir, rep.symbol, rep.research_date)
if video is not None:
    st.markdown("**Research video**")
    details = [
        x
        for x in (
            f"{video.duration_sec / 60:.1f} min" if video.duration_sec else None,
            video.style,
            video.language,
            video.video_path.name,
        )
        if x
    ]
    st.caption(" · ".join(details))
    try:
        st.video(
            str(video.video_path),
            subtitles=str(video.subtitles_path) if video.subtitles_path else None,
        )
    except Exception as exc:  # a broken or locked file should not break the page
        st.warning(f"Could not play {video.video_path.name}: {exc}")
else:
    st.caption("No video for this research yet. Ask for one on the Requests page.")
    st.page_link("views/requests.py", label="Request a video", icon=":material/assignment_add:")

if rec.rationale:
    st.markdown(f"> {rec.rationale}")
if rep.key_takeaways:
    st.markdown("\n".join(f"- {t}" for t in rep.key_takeaways))

# This research beside the forecast
ctx = research_context_for_date([rep], pd.Timestamp.today().date())
if ctx:
    inline_help("This research and the forecast", "rs_weight")
    st.info(
        "The daily forecast does not use research; it is shown for comparison. "
        f"Weight in the ranking above: **{ctx['weight']:.2f}** "
        f"(age {ctx['age_days']} days; it halves every 30 days and is zero after 120)."
    )

registry = PredictionRegistry(storage_paths=paths)
preds = registry.get_predictions(symbol=symbol)
if not preds.empty and "research_json" in preds.columns:
    latest_pred = preds.sort_values("target_date", ascending=False).iloc[0]
    try:
        snap = json.loads(latest_pred.get("research_json") or "{}")
    except (TypeError, ValueError):
        snap = {}
    if snap:
        agree = snap.get("agrees_with_model")
        if agree is True:
            verdict = "agrees with"
        elif agree is False:
            verdict = "disagrees with"
        else:
            verdict = "is neutral to"
        st.markdown(
            f"Latest prediction for **{latest_pred['target_date']}** is "
            f"**{latest_pred['signal']}** ({float(latest_pred['up_probability']):.0%} up). "
            f"Research from {snap.get('research_date')} {verdict} it."
        )

inline_help("Everything in the research file", "rs_details")
tabs = st.tabs(
    ["Report", "Scores", "Catalysts & risks", "News", "Financials", "Events", "Sources", "Raw JSON"]
)

with tabs[0]:
    md = rf.read_markdown()
    st.markdown(md if md else "_No matching .md report found._")

with tabs[1]:
    st.dataframe(
        pd.DataFrame([{"Score": k, "Value": v} for k, v in s.model_dump().items()]).astype(
            {"Value": "float64"}
        ),
        width="stretch",
        hide_index=True,
    )

with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Catalysts**")
        if rep.catalysts:
            st.dataframe(
                pd.DataFrame([c.model_dump() for c in rep.catalysts]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("None listed.")
    with c2:
        st.markdown("**Risks**")
        if rep.risks:
            st.dataframe(
                pd.DataFrame([r.model_dump() for r in rep.risks]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("None listed.")

with tabs[3]:
    if rep.news:
        news_df = pd.DataFrame([n.model_dump() for n in rep.news]).sort_values(
            "date", ascending=False
        )
        st.dataframe(news_df, width="stretch", hide_index=True)
    else:
        st.caption("No news listed.")

with tabs[4]:
    st.markdown("**Fundamentals**")
    fund = {k: v for k, v in rep.fundamentals.model_dump().items() if k != "source_ids"}
    fund_rows = [{"Field": k, "Value": "-" if v is None else str(v)} for k, v in fund.items()]
    st.dataframe(
        pd.DataFrame(fund_rows),
        width="stretch",
        hide_index=True,
    )
    if rep.earnings:
        st.markdown("**Earnings**")
        st.dataframe(
            pd.DataFrame([e.model_dump() for e in rep.earnings]),
            width="stretch",
            hide_index=True,
        )
    if rep.dividends.history:
        st.markdown(
            f"**Dividends** · yield {rep.dividends.dividend_yield_pct}% · "
            f"TTM DPS {rep.dividends.trailing_12m_dps_pkr} PKR"
        )
        st.dataframe(
            pd.DataFrame([d.model_dump() for d in rep.dividends.history]),
            width="stretch",
            hide_index=True,
        )
    if rep.analyst_views:
        st.markdown("**Analyst views**")
        st.dataframe(
            pd.DataFrame([a.model_dump() for a in rep.analyst_views]),
            width="stretch",
            hide_index=True,
        )

with tabs[5]:
    if rep.upcoming_events:
        st.dataframe(
            pd.DataFrame([e.model_dump() for e in rep.upcoming_events]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No upcoming events listed.")

with tabs[6]:
    links = load_links(store.research_dir)
    for src in rep.sources:
        url = lasting_url(src.url, links)
        title = src.title or url or src.id
        link = f"[{title}]({url})" if url else title
        parts = [link, src.publisher, str(src.published_date or "no date")]
        parts.append(link_note(src.url, links))
        st.markdown(f"- **[{src.id}]** " + " · ".join(x for x in parts if x))
    if rep.data_gaps:
        st.markdown("**Data gaps**")
        st.markdown("\n".join(f"- {g}" for g in rep.data_gaps))

with tabs[7]:
    for warn in rf.warnings:
        st.warning(warn)
    st.json(json.loads(rf.path.read_text(encoding="utf-8-sig")))

disclaimer()
