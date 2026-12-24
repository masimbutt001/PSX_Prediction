"""Calendar: coming dividends and meetings, the newest results and the newest payouts."""

import pandas as pd
import streamlit as st

from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import section_title
from psx_predictor.dashboard.components.ui import disclaimer, page_header
from psx_predictor.dashboard.theme import palette

STOCK_PAGE = "views/stock.py"
ALL, OWN = "All stocks", "My shares"

p = palette()
page_header(
    "Calendar",
    "Coming dividends and meetings, and what the newest results and payouts were.",
)
own = state.own_symbols()
followed = sorted({*state.symbols(), *own})
choice: str | None = ALL
if own:
    choice = st.segmented_control(
        "Show", [ALL, OWN], default=ALL, label_visibility="collapsed", key="cal_filter"
    )
chosen = own if choice == OWN else followed


def _day(value: object) -> str:
    return f"{pd.Timestamp(str(value)):%a %d %b}"


def _colour(v: object) -> str:
    if not isinstance(v, (int, float)) or pd.isna(v) or v == 0:
        return ""
    return f"color: {p.up if v > 0 else p.down}"


with st.container(border=True):
    section_title("Coming up", "cal_coming")
    coming = state.coming_events()
    coming = coming[coming["symbol"].isin(chosen)]
    if coming.empty:
        st.info("Nothing is listed for these stocks in the next 60 days.")
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "Date": coming["date"].map(_day),
                    "Stock": coming["symbol"],
                    "What": coming["what"],
                    "Details": coming["note"],
                }
            ),
            hide_index=True,
            width="stretch",
            row_height=36,
            column_config={
                "Date": st.column_config.TextColumn(width="small"),
                "Stock": st.column_config.TextColumn(width="small"),
                "What": st.column_config.TextColumn(width="large"),
            },
        )
    st.caption(
        "Companies call the meeting on their results about a week before it. Most results come in "
        "late January and February, late April, August and September, and late October."
    )

with st.container(border=True):
    section_title("Newest results", "cal_results")
    results = state.company_results()
    results = results[results["symbol"].isin(chosen)] if len(results) else results
    if results.empty:
        st.info("No company figures yet. The next daily run reads them.")
    else:
        view = pd.DataFrame(
            {
                "Stock": results["symbol"],
                "Announced": [
                    f"{day:%d %b %Y}" if pd.notna(day) else "—" for day in results["announced"]
                ],
                "Period": [
                    f"{'Year' if kind == 'year' else 'Quarter'} to {end:%b %Y}"
                    for kind, end in zip(results["kind"], results["period_end"], strict=True)
                ],
                "Accounts": results["accounts"],
                "EPS": results["eps"],
                "Before": results["eps_before"],
                "Change": results["change"],
                "Sales": results["sales_change"] * 100,
            }
        )
        st.dataframe(
            view.style.map(_colour, subset=["Sales"]).apply(
                lambda column: [_colour(float(score)) for score in results["score"]],
                subset=["Change"],
            ),
            hide_index=True,
            width="stretch",
            row_height=36,
            placeholder="—",
            column_config={
                "Stock": st.column_config.TextColumn(width="small", pinned=True),
                "EPS": st.column_config.NumberColumn("Earned per share (Rs)", format="%.2f"),
                "Before": st.column_config.NumberColumn("A year before (Rs)", format="%.2f"),
                "Sales": st.column_config.NumberColumn("Company's own sales", format="%+.0f%%"),
            },
        )

with st.container(border=True):
    section_title("Newest payouts", "cal_payouts")
    paid = state.past_payouts()
    paid = paid[paid["symbol"].isin(chosen)].head(30)
    if paid.empty:
        st.info("No payouts yet. The next daily run reads them.")
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "Stock": paid["symbol"],
                    "Ex-date": pd.to_datetime(paid["ex_date"]),
                    "Payout": paid["what"],
                    "Yield": paid["yield"] * 100,
                }
            ),
            hide_index=True,
            width="stretch",
            row_height=36,
            column_config={
                "Stock": st.column_config.TextColumn(width="small", pinned=True),
                "Ex-date": st.column_config.DateColumn(format="DD MMM YYYY"),
                "Payout": st.column_config.TextColumn(width="large"),
                "Yield": st.column_config.NumberColumn("Part of the price", format="%.1f%%"),
            },
        )

disclaimer()
