"""Ranking: one rating rule for all followed stocks, and how past ratings turned out."""

import pandas as pd
import streamlit as st

from psx_predictor.companies.shariah import load_shariah
from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import section_title
from psx_predictor.dashboard.components.ui import disclaimer, page_header
from psx_predictor.dashboard.theme import palette
from psx_predictor.research.ranking import GROUPS
from psx_predictor.research.track import MONTHS, OWN, RESEARCH, summary, verdict

p = palette()
page_header(
    "Ranking",
    "All followed stocks rated by the same fixed rules, against each other, and what became of "
    "earlier ratings.",
)
TONES = {"BUY": p.up, "SELL": p.down}


def _rating_colour(v: object) -> str:
    return f"color: {TONES[v]}; font-weight: 600" if isinstance(v, str) and v in TONES else ""


def _sign_colour(v: object) -> str:
    if not isinstance(v, (int, float)) or pd.isna(v) or v == 0:
        return ""
    return f"color: {p.up if v > 0 else p.down}"


def show_ranking() -> None:
    section_title("Today's ranking", "rk_table")
    table = state.stock_ranking()
    if table.empty:
        st.info("There are not enough company figures yet. The daily run collects them.")
        return
    counts = table["rating"].value_counts()
    st.caption(
        f"Prices of {pd.Timestamp(table['date'].iloc[0]):%d %b %Y}. "
        + ", ".join(f"{int(counts.get(r, 0))} {r}" for r in ("BUY", "HOLD", "SELL"))
        + ". This puts facts in order and is not a forecast: in a test of similar rules on "
        "2023 to 2026 prices the best stocks did no better than the weakest ones."
    )
    stances = state.research_stances()
    view = pd.DataFrame(
        {
            "Rank": table["rank"],
            "Stock": table["symbol"],
            "Rating": table["rating"],
            "Research": [stances.get(s, "").upper() or "—" for s in table["symbol"]],
            "Score": table["score"],
            **{g.capitalize(): table[g] for g in GROUPS},
            "Price": table["price"],
            "Low": table["low"],
            "Middle": table["middle"],
            "High": table["high"],
            "Gap": (table["middle"].astype(float) / table["price"] - 1) * 100,
            "Note": table["weak"].map({True: "Earnings swing a lot", False: ""}),
        }
    )
    st.dataframe(
        view.style.map(_rating_colour, subset=["Rating"]).map(_sign_colour, subset=["Gap"]),
        hide_index=True,
        width="stretch",
        height=36 * (len(view) + 1) + 3,
        row_height=36,
        placeholder="—",
        column_config={
            "Rank": st.column_config.NumberColumn(width="small", pinned=True),
            "Stock": st.column_config.TextColumn(width="small", pinned=True),
            "Research": st.column_config.TextColumn(help="Rating of the newest research file"),
            "Score": st.column_config.ProgressColumn(
                format="%.0f", min_value=0, max_value=100, help="Average of the four groups"
            ),
            **{g.capitalize(): st.column_config.NumberColumn(format="%.0f") for g in GROUPS},
            "Price": st.column_config.NumberColumn(format="%,.2f"),
            "Low": st.column_config.NumberColumn("Fair: low", format="%,.0f"),
            "Middle": st.column_config.NumberColumn("Fair: middle", format="%,.0f"),
            "High": st.column_config.NumberColumn("Fair: high", format="%,.0f"),
            "Gap": st.column_config.NumberColumn(
                "Middle against price",
                format="%+.0f%%",
                help="Above zero: worth more than it costs",
            ),
        },
    )
    st.page_link(
        "views/research.py", label="See the numbers of one stock", icon=":material/menu_book:"
    )


def show_track() -> None:
    section_title("How earlier ratings did", "rk_track")
    table = state.rating_track()
    if table.empty:
        st.info("There are no ratings with prices yet.")
        return
    for source in (RESEARCH, OWN):
        if source in set(table["source"]):
            st.markdown(f"**{source}:** {verdict(table, source)}")
        elif source == OWN:
            st.markdown(f"**{source}:** the daily run saves the first ranking at its next run.")
    rows = summary(table)
    view = pd.DataFrame(
        {"Source": rows["source"], "Rating": rows["rating"], "Calls": rows["calls"]}
    )
    for m in MONTHS:
        view[f"After {m} month{'s' if m > 1 else ''}"] = rows[f"mean_{m}m"].astype(float) * 100
        view[f"Calls, {m} m"] = rows[f"count_{m}m"]
    view["So far"] = rows["mean_now"].astype(float) * 100
    points = [c for c in view.columns if c.startswith("After") or c == "So far"]
    st.dataframe(
        view.style.map(_rating_colour, subset=["Rating"])
        .map(_sign_colour, subset=points)
        .format({c: "{:+.1f}" for c in points}, na_rep="—"),
        hide_index=True,
        width="stretch",
        placeholder="—",
    )
    st.caption(
        "Average lead over the KSE-100 in percentage points, dividends included. A good BUY is "
        "above zero, a good SELL below it."
    )
    with st.expander(f"Every rating ({len(table)})"):
        each = table.sort_values(["day", "symbol"], ascending=[False, True])
        list_view = pd.DataFrame(
            {
                "Date": each["day"].map(lambda d: f"{d:%d %b %Y}"),
                "Stock": each["symbol"],
                "Source": each["source"],
                "Rating": each["rating"],
                **{f"{m} m": each[f"ahead_{m}m"] * 100 for m in MONTHS},
                "So far": each["ahead_now"] * 100,
            }
        )
        numbers = [*(f"{m} m" for m in MONTHS), "So far"]
        st.dataframe(
            list_view.style.map(_rating_colour, subset=["Rating"])
            .map(_sign_colour, subset=numbers)
            .format({c: "{:+.1f}" for c in numbers}, na_rep="—"),
            hide_index=True,
            width="stretch",
            placeholder="—",
        )


def show_shariah() -> None:
    section_title("Close to a Shariah limit", "rk_shariah")
    screen = load_shariah()
    states = {"near": "Close to the limit", "over": "Past the limit, allowed by PSX"}
    rows = [
        {
            "Stock": symbol,
            "Ratio": r.name,
            "Percent": r.value,
            "Limit": f"{'at least' if r.is_minimum else 'below'} {r.limit:g}",
            "State": states[r.state],
            "Remark": screen.remarks.get(symbol, ""),
        }
        for symbol, ratios in sorted(screen.ratios.items())
        for r in ratios
        if r.state in states and symbol in state.symbols()
    ]
    if rows:
        st.dataframe(
            pd.DataFrame(rows).style.format({"Percent": "{:.2f}"}),
            hide_index=True,
            width="stretch",
            column_config={"Remark": st.column_config.TextColumn(width="large")},
        )
    st.caption(
        f"All other followed stocks are well inside the limits. From PSX "
        f"[notice {screen.notice}]({screen.source}) of {screen.published:%d %b %Y}, accounts to "
        f"{screen.accounts_to:%d %b %Y}."
    )


for show in (show_ranking, show_track, show_shariah):
    with st.container(border=True):
        show()

disclaimer()
