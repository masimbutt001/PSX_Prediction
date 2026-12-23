"""My portfolio: the shares the user owns, their profit, risk and today's forecasts."""

import pandas as pd
import streamlit as st

from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import section_title
from psx_predictor.dashboard.components.ui import (
    disclaimer,
    fmt_pct,
    kpi_row,
    page_header,
    tone_of,
)
from psx_predictor.dashboard.theme import palette, text
from psx_predictor.portfolio.holdings import (
    clean_holdings,
    load_holdings,
    portfolio_risk,
    save_holdings,
    value_holdings,
)

STOCK_PAGE = "views/stock.py"
SAVED_KEY = "my_saved_note"

p = palette()
paths = state.get_paths()
cfg = state.get_config()
names = {s.symbol: s.name for s in cfg.stocks}
holdings = load_holdings(paths)

page_header(
    "My portfolio",
    "The shares you own, what they are worth and how much they could swing. "
    "Saved only on this computer.",
)
if SAVED_KEY in st.session_state:
    st.toast(st.session_state.pop(SAVED_KEY), icon=":material/check:")


def _rs(value: float, signed: bool = False) -> str:
    sign = "-" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}Rs {abs(value):,.0f}"


def _show(folio_holdings: pd.DataFrame) -> None:
    own = sorted(folio_holdings["symbol"].unique())
    folio = value_holdings(
        folio_holdings,
        {s: state.prices(s) for s in own},
        sectors={s.symbol: s.sector for s in cfg.stocks},
        listed=set(names),
    )
    if folio.without_price:
        st.warning(f"No prices saved for {', '.join(folio.without_price)} yet.")
    table = folio.positions
    if table.empty:
        return
    risk = portfolio_risk(folio.weights, {s: state.adjusted_closes(s) for s in table["symbol"]})

    value, day = folio.total("value"), folio.total("day_change")
    profit, cost = folio.total("profit"), folio.total("cost")
    before = value - day
    day_pct = day / before * 100 if before else 0.0
    dated = int(folio_holdings["buy_date"].notna().sum())
    kpi_row(
        [
            (
                "Value",
                _rs(value),
                f"{fmt_pct(day_pct)} ({_rs(day, True)}) on {pd.Timestamp(folio.as_of):%d %b}",
                tone_of(day),
            ),
            (
                "Profit or loss",
                _rs(profit, True),
                f"{fmt_pct(profit / cost * 100)} on {_rs(cost)} paid",
                tone_of(profit),
            ),
            (
                "Dividends since you bought",
                _rs(folio.total("dividends")) if dated else "—",
                "Before tax"
                if dated == len(folio_holdings)
                else f"{dated} of {len(folio_holdings)} rows have a purchase date",
                "muted",
            ),
            (
                "Bad month",
                _rs(-risk.bad_month * value) if risk else "—",
                f"{-risk.bad_month:.0%} or worse, 1 month in 20"
                if risk
                else "Not enough price history",
                "muted",
            ),
        ],
        ["my_value", "my_profit", "my_dividends", "my_bad_month"],
    )

    snap = state.snapshot().set_index("symbol")
    view = pd.DataFrame(
        {
            "Stock": table["symbol"],
            "Forecast": table["symbol"].map(snap["signal"]).fillna("—"),
            "Chance of UP": table["symbol"].map(snap["up_prob"]) * 100,
            "Shares": table["shares"],
            "Paid": table["avg_price"],
            "Price": table["price"],
            "Value": table["value"],
            "Today": table["day_change"],
            "Profit": table["profit"],
            "Profit %": table["profit"] / table["cost"] * 100,
            "Dividends": table["dividends"],
            "Part of money": table["symbol"].map(folio.weights) * 100,
            "Part of risk": table["symbol"].map(risk.shares_of_risk) * 100 if risk else None,
        }
    ).sort_values("Value", ascending=False, ignore_index=True)

    def _move(v: object) -> str:
        if not isinstance(v, (int, float)) or pd.isna(v) or v == 0:
            return ""
        return f"color: {p.up if v > 0 else p.down}"

    def _call(v: object) -> str:
        colour = {"BUY": p.up, "SELL": p.down}.get(str(v))
        return f"color: {colour}; font-weight: 700" if colour else f"color: {p.muted}"

    st.write("")
    with st.container(border=True):
        section_title("Your stocks", "my_table")
        event = st.dataframe(
            view.style.map(_move, subset=["Today", "Profit", "Profit %"]).map(
                _call, subset=["Forecast"]
            ),
            hide_index=True,
            width="stretch",
            row_height=36,
            on_select="rerun",
            selection_mode="single-row",
            key="my_table",
            column_config={
                "Stock": st.column_config.TextColumn(width="small", pinned=True),
                "Forecast": st.column_config.TextColumn(width="small"),
                "Shares": st.column_config.NumberColumn(format="localized"),
                "Paid": st.column_config.NumberColumn("Paid per share", format="%.2f"),
                "Price": st.column_config.NumberColumn("Last close", format="%.2f"),
                "Value": st.column_config.NumberColumn("Value (Rs)", format="%,.0f"),
                "Today": st.column_config.NumberColumn("Last day (Rs)", format="%+,.0f"),
                "Profit": st.column_config.NumberColumn("Profit (Rs)", format="%+,.0f"),
                "Profit %": st.column_config.NumberColumn(format="%+.1f%%"),
                "Dividends": st.column_config.NumberColumn("Dividends (Rs)", format="%,.0f"),
                "Part of money": st.column_config.NumberColumn(format="%.0f%%"),
                "Part of risk": st.column_config.NumberColumn(format="%.0f%%"),
                "Chance of UP": st.column_config.NumberColumn(format="%.0f%%"),
            },
        )
        picked = event.selection.rows if event and hasattr(event, "selection") else []
        if picked and str(view.iloc[picked[0]]["Stock"]) in names:
            state.select_symbol(str(view.iloc[picked[0]]["Stock"]))
            st.switch_page(STOCK_PAGE)
        st.caption("Click a row to open that stock.")

    coming = state.coming_events()
    notes = [
        f"{e.symbol}, {pd.Timestamp(e.date):%a %d %b}: {e.what}."
        for e in coming[coming["symbol"].isin(table["symbol"])].itertuples(index=False)
    ] + list(folio.notes)
    if notes:
        with st.container(border=True):
            section_title("Things to check", "my_checks")
            st.html("".join(f'<div class="psx-row">{text(n)}</div>' for n in notes))


if holdings.empty:
    st.info("Enter the shares you own below to see their value, profit and risk.")
else:
    _show(holdings)

st.write("")
with st.expander(
    "Change your shares" if len(holdings) else "Enter your shares", expanded=holdings.empty
):
    section_title("Shares you own", "my_edit", level=5)
    choices = state.tradable_symbols()
    start = holdings[["symbol", "shares", "buy_price", "buy_date"]].copy()
    start["shares"] = pd.to_numeric(start["shares"], errors="coerce").astype("Int64")
    start["buy_price"] = pd.to_numeric(start["buy_price"], errors="coerce").astype(float)
    start["buy_date"] = pd.to_datetime(start["buy_date"], errors="coerce")
    edited = st.data_editor(
        start,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"my_editor_{len(holdings)}",
        column_config={
            "symbol": st.column_config.SelectboxColumn("Stock", options=choices, required=True),
            "shares": st.column_config.NumberColumn(
                "Shares you own", min_value=1, step=1, format="localized"
            ),
            "buy_price": st.column_config.NumberColumn(
                "Price you paid per share (Rs)", min_value=0.01, format="%.2f"
            ),
            "buy_date": st.column_config.DateColumn(
                "Bought on (optional)", format="DD MMM YYYY", max_value=pd.Timestamp.now().date()
            ),
        },
    )
    if st.button("Save", type="primary", icon=":material/save:", key="my_save"):
        rows, problems = clean_holdings(edited, set(choices), before=holdings)
        if problems:
            for message in problems:
                st.error(message)
        else:
            save_holdings(paths, rows)
            st.session_state[SAVED_KEY] = (
                f"Saved {len(rows)} row{'' if len(rows) == 1 else 's'}."
                if len(rows)
                else "Your list is empty now."
            )
            st.rerun()

disclaimer()
