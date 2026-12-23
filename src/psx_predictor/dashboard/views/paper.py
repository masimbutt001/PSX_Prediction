"""Paper trading: every strategy with pretend money, against holding all KMI-30 stocks."""

import pandas as pd
import streamlit as st

from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import section_title
from psx_predictor.dashboard.components.quant_figures import lines_chart
from psx_predictor.dashboard.components.ui import disclaimer, page_header
from psx_predictor.dashboard.theme import palette
from psx_predictor.paper.accounts import MIN_SESSIONS_FOR_VERDICT, START_CASH, verdict
from psx_predictor.paper.decisions import ACCOUNTS, FORECAST, HOLD_ALL, SWING, split_list

CHART_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
INDEX_NAME = "KMI-30 index"

p = palette()
page_header(
    "Paper trading",
    f"Every strategy with Rs {START_CASH:,.0f} of pretend money, decided before each session "
    "and filled at real prices with real costs.",
)
data = state.paper_results()
summary, notes = data["summary"], data["notes"]


def _day(session: str) -> str:
    return f"{pd.Timestamp(session):%a %d %b %Y}"


def _colour(v: object) -> str:
    if not isinstance(v, (int, float)) or pd.isna(v) or v == 0:
        return ""
    return f"color: {p.up if v > 0 else p.down}"


def _accounts_table() -> None:
    sessions = int(summary["sessions"].max())
    with st.container(border=True):
        section_title("How each account is doing", "pt_result")
        st.caption(
            f"Started after the close of {_day(summary['since'].min())}. "
            + (
                "The first orders fill when the market opens next."
                if sessions == 0
                else f"{sessions} trading day{'' if sessions == 1 else 's'} so far. "
                f"Wait for at least {MIN_SESSIONS_FOR_VERDICT} before you trust a result."
                if sessions < MIN_SESSIONS_FOR_VERDICT
                else f"{sessions} trading days so far."
            )
        )
        view = pd.DataFrame(
            {
                "Account": summary["account"],
                "Value": summary["value"],
                "Result": summary["gain"] * 100,
                "Lead": pd.to_numeric(summary["vs_hold"]).fillna(0.0) * 100,
                "Largest fall": summary["max_fall"] * 100,
                "Invested": summary["avg_invested"] * 100,
                "Trades": summary["trades"],
                "Costs": summary["costs"],
                "So far": [verdict(r) for _, r in summary.iterrows()],
                "Rule": summary["key"].map(lambda k: ACCOUNTS[k].rule if k in ACCOUNTS else ""),
            }
        )
        st.dataframe(
            view.style.map(_colour, subset=["Result", "Lead"]),
            hide_index=True,
            width="stretch",
            height=36 * (len(view) + 1) + 3,
            row_height=36,
            column_config={
                "Account": st.column_config.TextColumn(width="medium", pinned=True),
                "Value": st.column_config.NumberColumn("Value (Rs)", format="%,.0f"),
                "Result": st.column_config.NumberColumn(format="%+.2f%%"),
                "Lead": st.column_config.NumberColumn(
                    format="%+.2f%%", help="Result minus holding all KMI-30 stocks"
                ),
                "Largest fall": st.column_config.NumberColumn(format="%.1f%%"),
                "Invested": st.column_config.NumberColumn(
                    format="%.0f%%", help="Average part of the money that was in stocks"
                ),
                "Costs": st.column_config.NumberColumn("Costs (Rs)", format="%,.0f"),
                "So far": st.column_config.TextColumn(width="medium"),
                "Rule": st.column_config.TextColumn(width="large"),
            },
        )


def _chart() -> None:
    values = data["values"].pivot(index="session", columns="account", values="value").sort_index()
    if len(values) < 2:
        return
    with st.container(border=True):
        section_title("Value over time", "pt_chart")
        first = [k for k in (FORECAST, SWING, summary["key"].iloc[0]) if k in values.columns]
        chosen = st.multiselect(
            "Accounts",
            [k for k in ACCOUNTS if k in values.columns and k != HOLD_ALL],
            default=list(dict.fromkeys(k for k in first if k != HOLD_ALL)),
            format_func=lambda k: ACCOUNTS[k].name,
            max_selections=4,
        )
        lines = values[[HOLD_ALL, *chosen]].rename(columns={k: a.name for k, a in ACCOUNTS.items()})
        index = data["index"]
        if not index.empty:
            level = index.set_index("session")["kmi30"].reindex(values.index).ffill()
            if level.notna().all():
                lines[INDEX_NAME] = level / float(level.iloc[0]) * START_CASH
        fig = lines_chart(lines, height=340)
        fig.update_yaxes(title_text="Rs", tickformat=",.0f")
        st.plotly_chart(fig, width="stretch", config=CHART_CFG)


def _one_account() -> None:
    key = st.selectbox(
        "Look inside an account",
        [k for k in ACCOUNTS if k in set(notes["account"])],
        format_func=lambda k: ACCOUNTS[k].name,
        key="pt_account",
    )
    st.caption(ACCOUNTS[key].rule)
    newest = notes[notes["account"] == key].sort_values("session").iloc[-1]
    wanted = set(split_list(newest["holds"]))
    held = data["positions"]
    held = held[held["account"] == key] if not held.empty else held
    now = set(held["symbol"]) if not held.empty else set()
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        section_title("What it owns", "pt_holdings")
        buys, sells = sorted(wanted - now), sorted(now - wanted)
        st.markdown(
            f"Decided after {_day(newest['session'])}. "
            + (f"**Will buy:** {', '.join(buys)}. " if buys else "")
            + (f"**Will sell:** {', '.join(sells)}." if sells else "")
            + ("" if buys or sells else "No changes at the next open.")
        )
        if held.empty:
            st.caption("All money is in cash.")
        else:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Stock": held["symbol"],
                        "Shares": held["shares"],
                        "Since": pd.to_datetime(held["opened"]).dt.strftime("%d %b %Y"),
                        "Value": held["value"],
                        "Profit": (held["value"] / held["paid"] - 1.0) * 100,
                    }
                ).style.map(_colour, subset=["Profit"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "Value": st.column_config.NumberColumn("Value (Rs)", format="%,.0f"),
                    "Profit": st.column_config.NumberColumn(format="%+.1f%%"),
                },
            )
    with right, st.container(border=True):
        section_title("Latest trades", "pt_trades")
        trades = data["trades"]
        trades = trades[trades["account"] == key] if not trades.empty else trades
        if trades.empty:
            st.caption("No trades yet.")
        else:
            newest_first = trades.iloc[::-1].head(40)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Day": pd.to_datetime(newest_first["session"]).dt.strftime("%d %b %Y"),
                        "Stock": newest_first["symbol"],
                        "Order": newest_first["side"].str.title(),
                        "Shares": newest_first["shares"],
                        "Price": newest_first["price"],
                        "Profit": newest_first["profit"],
                    }
                ).style.map(_colour, subset=["Profit"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "Price": st.column_config.NumberColumn(format="%.2f"),
                    "Profit": st.column_config.NumberColumn("Profit (Rs)", format="%+,.0f"),
                },
            )


if summary.empty:
    st.info(
        "The accounts start with the next daily run, after the market closes. Each strategy "
        "then writes down what it wants before anyone knows the next day's prices."
    )
else:
    _accounts_table()
    _chart()
    _one_account()
    missed = notes.loc[~notes["on_time"].astype(bool), "session"].nunique()
    if missed:
        st.caption(
            f"{missed} session{' was' if missed == 1 else 's were'} decided later because the "
            "daily run did not happen in time. The rules are the same, and forecasts were not "
            "made up afterwards."
        )

disclaimer()
