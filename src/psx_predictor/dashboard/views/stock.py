"""Stock detail: switcher, interactive price chart, prediction card, history, news, research."""

import pandas as pd
import streamlit as st

from psx_predictor.dashboard import data, state
from psx_predictor.dashboard.components.figures import (
    drivers_chart,
    price_chart,
    probability_gauge,
)
from psx_predictor.dashboard.components.help import (
    help_button,
    inline_help,
    section_title,
)
from psx_predictor.dashboard.components.jobs_panel import run_button
from psx_predictor.dashboard.components.quant_figures import (
    futures_chart,
    risk_cone_chart,
    smart_money_chart,
    vol_gauge,
)
from psx_predictor.dashboard.components.ui import (
    disclaimer,
    fmt_pct,
    sentiment_tag,
    signal_chip,
    tone_of,
)
from psx_predictor.dashboard.theme import palette, text

RANGES = {"1M": 22, "3M": 66, "6M": 128, "1Y": 252, "5Y": 1260, "All": None}

cfg = state.get_config()
p = palette()
symbol = state.selected_symbol()

picked = st.pills(
    "Stock",
    state.symbols(),
    default=symbol,
    selection_mode="single",
    label_visibility="collapsed",
)
if picked and picked != symbol:
    state.select_symbol(picked)
    st.rerun()

stock = cfg.get_stock(symbol)
df = state.prices(symbol)
preds = state.predictions()
latest = data.latest_prediction_per_symbol(preds).get(symbol)

# ---- Title row ----
t1, t2 = st.columns([3, 2], vertical_alignment="bottom")
with t1:
    name = stock.name if stock else ""
    sector = stock.sector if stock else ""
    if df.empty:
        price_html = '<span class="psx-muted">No price data</span>'
    else:
        close = float(df["close"].iloc[-1])
        chg = (close / float(df["close"].iloc[-2]) - 1) * 100 if len(df) > 1 else None
        price_html = (
            f'<span class="psx-value" style="font-size:34px">{close:,.2f}</span> '
            f'<span class="psx-note psx-{tone_of(chg)}" style="font-size:16px">'
            f"{fmt_pct(chg)}</span> "
            f'<span class="psx-muted" style="font-size:12px">PKR · close '
            f"{pd.Timestamp(df['trade_date'].iloc[-1]):%a %d %b %Y}</span>"
        )
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.html(
            f'<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">'
            f'<span style="font-size:28px;font-weight:700">{text(symbol)}</span>'
            f'<span class="psx-muted">{text(name)}</span>'
            f'<span class="psx-pill" style="height:24px">{text(sector)}</span></div>'
            f'<div style="margin-top:4px">{price_html}</div>',
            width="content",
        )
        help_button("sd_title")
with t2:
    b1, b3, b2 = st.columns(3)
    with b3:
        run_button(
            "Update prices",
            "update_prices",
            symbols=[symbol],
            key="sd_update",
            icon=":material/download_for_offline:",
            help=f"Fetch the newest sessions for {symbol} in the background",
            width="stretch",
        )
    if b1.button(
        "Refresh prediction",
        icon=":material/bolt:",
        type="primary",
        width="stretch",
        help="Run the live predictor for this stock and log the result",
    ):
        with st.spinner(f"Predicting the next session for {symbol}…"):
            try:
                from psx_predictor.predictions.predictor import LivePredictor

                LivePredictor(storage_paths=state.get_paths()).generate_prediction(
                    symbol, log_to_registry=True
                )
                state.refresh()
                st.toast(f"New prediction logged for {symbol}", icon=":material/check:")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not generate a prediction: {exc}")
    if not df.empty:
        b2.download_button(
            "Prices CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{symbol}_prices.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

if df.empty:
    with st.container(border=True):
        st.warning(f"No price data for {symbol} yet.")
        run_button(
            f"Update {symbol} now",
            "update_prices",
            symbols=[symbol],
            key="sd_update_missing",
            primary=True,
            icon=":material/download:",
            help=f"Runs `psx data update --symbols {symbol}` in the background",
        )
        st.caption(
            f"Same as running `uv run psx data update --symbols {symbol}` in a terminal. "
            "Progress shows at the top of the page."
        )
    st.stop()

left, right = st.columns([2.3, 1], gap="large")

# ---- Chart ----
with left:
    with st.container(border=True):
        section_title("Price chart", "sd_chart")
        c1, c2 = st.columns([1, 2.2], vertical_alignment="center")
        rng = (
            c1.segmented_control(
                "Range", list(RANGES), default="6M", label_visibility="collapsed", key="sd_range"
            )
            or "6M"
        )
        inds = (
            c2.pills(
                "Indicators",
                [
                    "SMA 20",
                    "SMA 50",
                    "Bollinger",
                    "Volume",
                    "Heikin-Ashi",
                    "Parabolic SAR",
                    "Patterns",
                ],
                default=["SMA 20", "SMA 50", "Volume"],
                selection_mode="multi",
                label_visibility="collapsed",
                key="sd_inds",
            )
            or []
        )
        n = RANGES[rng]
        view = df if n is None else df.tail(n + 50)  # extra rows so SMA 50 starts on screen
        forecast = None
        if latest and latest.get("target_date"):
            forecast = (str(latest["target_date"]), float(latest["up_probability"]))
        indicators = state.chart_indicators(symbol)
        fig = price_chart(
            view,
            symbol,
            sma20="SMA 20" in inds,
            sma50="SMA 50" in inds,
            bollinger="Bollinger" in inds,
            volume="Volume" in inds,
            forecast=forecast,
            indicators=indicators.tail(len(view)) if not indicators.empty else None,
            heikin_ashi="Heikin-Ashi" in inds,
            psar="Parabolic SAR" in inds,
            patterns="Patterns" in inds,
        )
        if n is not None and len(df) > n:
            start = pd.Timestamp(df["trade_date"].iloc[-n])
            end = pd.Timestamp(forecast[0] if forecast else df["trade_date"].iloc[-1])
            fig.update_xaxes(range=[start, end + pd.Timedelta(days=3)])
            vis = df.tail(n)
            lo, hi = float(vis["low"].min()), float(vis["high"].max())
            fig.update_yaxes(range=[lo * 0.97, hi * 1.03], row=1, col=1)
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        )
        st.caption(
            "Drag to zoom, double-click to reset. The marker after the last candle is "
            "the next-session forecast."
        )

    # stats strip
    closes = df["close"].astype(float)
    tail = df.tail(252)
    vol20 = closes.pct_change().tail(20).std() * 100
    avg_vol = float(df["volume"].tail(20).mean()) if "volume" in df.columns else None
    stats = [
        ("52-week high", f"{float(tail['high'].max()):,.2f}"),
        ("52-week low", f"{float(tail['low'].min()):,.2f}"),
        ("Daily volatility, 20d", f"{vol20:.2f}%"),
        ("Avg volume, 20d", f"{avg_vol / 1e6:,.2f}M" if avg_vol else "—"),
        ("1-year change", fmt_pct((closes.iloc[-1] / float(tail["close"].iloc[0]) - 1) * 100)),
        ("Sessions on file", f"{len(df):,}"),
    ]
    inline_help("Key numbers", "sd_stats")
    cols = st.columns(len(stats))
    for col, (lab, val) in zip(cols, stats, strict=True):
        col.html(
            f'<div class="psx-label">{text(lab)}</div>'
            f'<div class="psx-value" style="font-size:16px">{text(val)}</div>'
        )

    st.write("")
    with st.container(border=True):
        section_title("Chart signals", "sd_signals", level=6)
        sig_rows = data.signal_summary(state.chart_indicators(symbol))
        if sig_rows:
            st.dataframe(pd.DataFrame(sig_rows), hide_index=True, width="stretch")
            st.caption(
                "Signals are on prices as traded, latest session. They describe the chart; "
                "none of them has been shown to predict PSX prices on its own yet."
            )
        else:
            st.caption("Not enough price history for the chart signals.")

# ---- Prediction card ----
with right:
    with st.container(border=True):
        if not latest:
            section_title("Next session", "sd_next_session")
            st.info("No prediction logged for this stock yet. Use **Refresh prediction**.")
        else:
            up = float(latest["up_probability"])
            target = pd.Timestamp(str(latest["target_date"]))
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.html(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'align-items:center;gap:10px">'
                    f'<span style="font-weight:600;font-size:16px">Next session · '
                    f"{target:%a %d %b}</span>{signal_chip(latest.get('signal'))}</div>",
                )
                help_button("sd_next_session")
            g, info = st.columns([1, 1.1], vertical_alignment="center")
            g.plotly_chart(
                probability_gauge(up),
                width="stretch",
                config={"displayModeBar": False, "staticPlot": True},
            )
            conf = latest.get("confidence")
            rec = data.track_record(preds, last_n=60)
            rec_row = rec[rec["symbol"] == symbol]
            track = "—"
            if not rec_row.empty and int(rec_row["calls"].iloc[0]) > 0:
                r0 = rec_row.iloc[0]
                track = (
                    f"{float(r0['hit_rate']):.0%} of {int(r0['calls'])} calls "
                    f"(simple rule {float(r0['rule_rate']):.0%})"
                )
            research = data.parse_json(latest.get("research_json"))
            conf_txt = f"{float(conf):.0%}" if conf is not None and not pd.isna(conf) else "—"
            facts = [
                ("Confidence", conf_txt),
                ("Model", str(latest.get("model_name", "—"))),
                ("Research", str(research.get("stance", "—")).title()),
                ("Hit rate, 60 sessions", track),
            ]
            info.html(
                '<div style="display:flex;flex-direction:column;gap:8px;font-size:13px">'
                + "".join(
                    f'<div><span class="psx-muted">{text(k)}</span> <b>{text(v)}</b></div>'
                    for k, v in facts
                )
                + "</div>"
            )
            drivers = {
                k: float(v)
                for k, v in data.parse_json(latest.get("drivers_json")).items()
                if isinstance(v, (int, float))
            }
            if drivers:
                section_title("Why the model thinks this", "sd_drivers", level=6)
                st.plotly_chart(
                    drivers_chart(drivers), width="stretch", config={"displayModeBar": False}
                )
                st.caption(
                    "Bars to the right push today's chance of UP higher, bars to the left push "
                    "it lower."
                    if str(latest.get("model_name", "")).startswith("Shared")
                    else "Bars show how much the model relies on each input."
                )
            if research.get("agrees_with_model") is False:
                st.warning("The latest research disagrees with the model's direction.")

    ranking = state.ten_day_outlook()
    row = ranking[ranking["symbol"] == symbol] if not ranking.empty else ranking
    if not row.empty:
        with st.container(border=True):
            section_title("Next ten sessions, experiment", "sd_ten_day", level=6)
            place, stocks = int(row["rank"].iloc[0]), int(row["stocks"].iloc[0])
            st.markdown(
                f"Ranked **{place} of {stocks}**, with a {float(row['chance'].iloc[0]):.0%} chance "
                "to do better than the middle stock."
            )
            st.caption(
                "Do not trade on this. In the test on 2025 and 2026 the best-ranked stocks did "
                "not beat the others after costs. The Paper trading page follows it with "
                "pretend money."
            )


def _detail(item: pd.Series) -> str:
    """The numbers behind a results notice, under its headline."""
    said = item.get("detail")
    return f"<div>{text(said)}</div>" if isinstance(said, str) and said else ""


# ---- Tabs ----
tab_hist, tab_results, tab_money, tab_risk, tab_news, tab_research = st.tabs(
    [
        ":material/history: Prediction history",
        ":material/event_note: Results and dividends",
        ":material/account_balance: Smart money",
        ":material/shield: Risk",
        ":material/newspaper: News",
        ":material/menu_book: Research",
    ]
)
with tab_hist:
    inline_help("The last 40 predictions for this stock and how they turned out.", "sd_history")
    hist = data.prediction_history(preds, symbol, limit=40)
    if hist.empty:
        st.caption("No predictions logged for this stock yet.")
    else:
        hist["Chance of UP"] = hist["Chance of UP"] * 100

        def _res_color(v: object) -> str:
            return {
                "Correct": f"color: {p.up}; font-weight: 600",
                "Missed": f"color: {p.down}; font-weight: 600",
            }.get(str(v), f"color: {p.muted}")

        st.dataframe(
            hist.style.map(_res_color, subset=["Result"]),
            hide_index=True,
            width="stretch",
            column_config={
                "Chance of UP": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=100.0, format="%.0f%%"
                ),
                "Actual move": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )
with tab_results:
    inline_help(f"What {symbol} earned and paid out, and what is coming.", "sd_results")
    results = state.company_results()
    newest = results[results["symbol"] == symbol] if len(results) else results
    if len(newest):
        said = newest.iloc[0]
        when = pd.Timestamp(said["announced"]) if said["announced"] else None
        st.html(
            f'<div class="psx-row" style="align-items:flex-start">{sentiment_tag(said["label"])}'
            f"<div><div>{text(said['text'])}</div><div class='psx-muted' style='font-size:12px'>"
            + (f"Announced {when:%a %d %b %Y}" if when is not None else "Newest saved result")
            + "</div></div></div>"
        )
    coming = state.coming_events()
    for e in coming[coming["symbol"] == symbol].itertuples(index=False):
        note = f" {e.note}." if e.note else ""
        st.info(f"**{pd.Timestamp(e.date):%a %d %b %Y}:** {e.what}.{note}", icon=":material/event:")
    earned = state.company_figures(symbol)
    paid = state.past_payouts()
    paid = paid[paid["symbol"] == symbol]
    r_left, r_right = st.columns([3, 2], gap="large")
    with r_left:
        if earned.empty:
            st.caption("No company figures yet. The next daily run reads them.")
        else:
            table = pd.DataFrame(
                {
                    "Financial period": [
                        f"Year {r.fiscal_year}"
                        if r.kind == "year"
                        else f"Q{r.quarter} {r.fiscal_year}"
                        for r in earned.itertuples(index=False)
                    ],
                    "EPS": earned["eps"],
                    "EPS change": earned["eps_change"] * 100,
                    "Sales": earned["sales"] / 1000,
                    "Profit": earned["profit"] / 1000,
                }
            )

            def _change(v: object) -> str:
                if not isinstance(v, (int, float)) or pd.isna(v) or v == 0:
                    return ""
                return f"color: {p.up if v > 0 else p.down}"

            st.dataframe(
                table.style.map(_change, subset=["EPS change"]),
                hide_index=True,
                width="stretch",
                placeholder="—",
                column_config={
                    "EPS": st.column_config.NumberColumn("Earned per share (Rs)", format="%.2f"),
                    "EPS change": st.column_config.NumberColumn(
                        "Against a year before", format="%+.0f%%"
                    ),
                    "Sales": st.column_config.NumberColumn("Sales (Rs million)", format="%,.0f"),
                    "Profit": st.column_config.NumberColumn("Profit (Rs million)", format="%,.0f"),
                },
            )
            if len(newest) and newest.iloc[0]["accounts"] == "Group":
                st.caption("The table shows the company's own accounts, without the group.")
    with r_right:
        if paid.empty:
            st.caption("No payout saved for this stock yet.")
        else:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Ex-date": pd.to_datetime(paid["ex_date"]),
                        "Payout": paid["what"],
                        "Yield": paid["yield"] * 100,
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Ex-date": st.column_config.DateColumn(format="DD MMM YYYY"),
                    "Yield": st.column_config.NumberColumn("Part of the price", format="%.1f%%"),
                },
            )
with tab_money:
    inline_help(
        "Footprints big buyers and sellers leave in price and volume: heavy-volume days, "
        "where the stock closes in its range, and money flow running ahead of the price.",
        "sd_smart_money",
    )
    from psx_predictor.quant.smart_money import latest_reading

    sm = state.smart_money(symbol)
    reading = latest_reading(symbol, sm)
    if reading is None:
        st.caption("Need at least 40 sessions of prices with volume for the smart money view.")
    else:
        row = reading.to_row()
        m1, m2, m3, m4 = st.columns(4)
        chg = row["score_change_5d"]
        m1.metric(
            "Smart money score",
            f"{reading.score:+.0f}",
            None if chg is None else f"{chg:+.0f} in 5 sessions",
        )
        m2.metric("Reading", reading.label)
        m3.metric("Money flow, 20d", f"{reading.cmf:+.2f}")
        m4.metric(
            "Heavy days up / down, 10d",
            f"{reading.spikes_up} / {reading.spikes_down}",
        )
        if reading.reasons:
            st.html(
                '<ul style="margin:4px 0 8px 18px;padding:0">'
                + "".join(f"<li>{text(r)}</li>" for r in reading.reasons)
                + "</ul>"
            )
        section_title("Footprints, last 6 months", "sd_smart_money_chart", level=6)
        st.plotly_chart(
            smart_money_chart(sm),
            width="stretch",
            config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        )
        st.caption(
            "Prices and volume are adjusted for splits and bonus issues. The score shows "
            "footprints, not who traded: pumps and retail rushes leave them too. See the "
            "Smart money test in the Quant lab for how the score has done."
        )

    f1, f2 = st.columns([1.4, 1], gap="medium")
    with f1, st.container(border=True):
        section_title("Futures positioning", "sd_futures", level=6)
        from psx_predictor.flows.futures import latest_positioning

        fv = state.futures_view(symbol)
        pos = latest_positioning(fv)
        if not pos:
            st.caption(
                f"No futures data for {symbol}. Either it has no deliverable futures "
                "contract, or `psx flows update` has not run yet."
            )
        else:
            k1, k2, k3 = st.columns(3)
            share = pos["fut_share"]
            rel = pos["fut_share_rel"]
            k1.metric(
                "Futures share of volume",
                "—" if share is None else f"{share:.0%}",
                None if rel is None else f"{rel:.1f}x usual",
                delta_color="off",
            )
            basis = pos["basis"]
            z = pos["basis_z"]
            k2.metric(
                "Basis",
                "—" if basis is None else f"{basis:+.2%}",
                None if z is None else f"{z:+.1f} sd vs usual",
                delta_color="off",
            )
            k3.metric("Reading", pos["reading"] or "—")
            st.plotly_chart(
                futures_chart(fv),
                width="stretch",
                config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
            )
            st.caption(
                f"{pos['front_contract']} is the most active contract on {pos['date']}. "
                "Green bars are leveraged buying, red bars leveraged selling. PSX publishes "
                "no open interest, so this is volume and price only."
            )
    with f2, st.container(border=True):
        section_title("Insider filings and buy-backs", "sd_insiders", level=6)
        ev = state.insider_events(symbol)
        if ev.empty:
            st.caption(f"No insider filings or buy-back notices stored for {symbol}.")
        else:
            st.dataframe(
                ev.head(12).rename(
                    columns={
                        "date": "Date",
                        "kind": "Kind",
                        "title": "Title",
                        "document_url": "Filing",
                    }
                )[["Date", "Kind", "Title", "Filing"]],
                hide_index=True,
                width="stretch",
                column_config={"Filing": st.column_config.LinkColumn(display_text="Open")},
            )
            st.caption(
                "Filings are scanned forms, so open one to see who dealt, which way and how "
                "many shares."
            )
with tab_risk:
    inline_help(
        "How far the price could plausibly move over the next month, and how jumpy it is now.",
        "sd_risk",
    )
    rv = state.risk_view(symbol)
    cone = rv.get("cone")
    if cone is None:
        st.caption("Need at least 60 sessions of prices for the risk view.")
    else:
        cs = cone.summary()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("VaR 95%, 1 month", f"-{cs['var_95']:.1%}")
        r2.metric("Average loss in the worst 5%", f"-{cs['cvar_95']:.1%}")
        r3.metric("Likely range, 90%", f"{cs['low_5']:,.0f} to {cs['high_95']:,.0f}")
        r4.metric("Chance higher in a month", f"{cs['prob_up']:.0%}")
        section_title("Risk cone, next 21 sessions", "sd_risk_cone", level=6)
        st.plotly_chart(
            risk_cone_chart(rv["closes"], cone),
            width="stretch",
            config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        )
        st.caption(
            f"{cone.paths:,} simulated paths built from 5-session blocks of the last "
            f"{cone.sample_sessions} sessions of adjusted returns, each day capped at the "
            "10% circuit limit. Prices are adjusted for splits, bonus issues and dividends."
        )
    vol = rv.get("vol") or {}
    move = rv.get("move") or {}
    if vol or move:
        g1, g2 = st.columns(2)
        with g1, st.container(border=True):
            section_title("Volatility now", "sd_vol_gauge", level=6)
            if vol:
                st.plotly_chart(
                    vol_gauge(vol["percentile"], vol["vol_short"]),
                    width="stretch",
                    config={"displayModeBar": False, "staticPlot": True},
                )
                st.caption(
                    f"**{vol['regime']}**: the last {vol['short']} sessions were jumpier than "
                    f"{vol['percentile']:.0%} of the past {vol['history_sessions']} sessions. "
                    f"One-year volatility {vol['vol_1y']:.0%}; a typical day moves about "
                    f"{vol['daily_move']:.1%}."
                )
            else:
                st.caption("Not enough history for the volatility gauge.")
        with g2, st.container(border=True):
            section_title("Expected move around results", "sd_results_move", level=6)
            if move:
                w = move["window"]
                rows_m = [
                    (
                        "From volatility now",
                        f"±{move['vol_move']:.1%}",
                        f"Rs {move['vol_move_rs']:,.1f}",
                    ),
                    (
                        "Typical 3-session move",
                        f"±{move['typical_move']:.1%}",
                        f"Rs {move['typical_move'] * move['last_price']:,.1f}",
                    ),
                ]
                if move.get("results_move") is not None:
                    rows_m.append(
                        (
                            "After past results",
                            f"±{move['results_move']:.1%}",
                            f"Rs {move['results_move_rs']:,.1f}",
                        )
                    )
                st.dataframe(
                    pd.DataFrame(rows_m, columns=["Measure", "Move", "In rupees"]),
                    hide_index=True,
                    width="stretch",
                )
                if move.get("results_move") is not None:
                    st.caption(
                        f"Across {move['events']} past results notices the stock moved "
                        f"{move['ratio']:.1f}x its usual {w}-session move, and rose "
                        f"{move['up_share']:.0%} of the time."
                    )
                else:
                    st.caption(
                        f"{move['events'] or 'No'} past results notices in the stored news; "
                        "the results row needs at least 3. The other rows still apply."
                    )
            else:
                st.caption("Not enough history for the expected move.")
with tab_news:
    inline_help(f"Headlines and announcements matched to {symbol}.", "sd_news")
    items = state.news(symbol=symbol, limit=15)
    if items.empty:
        st.caption(f"No news matched to {symbol} yet.")
    else:
        rows = []
        for _, n in items.iterrows():
            score = n.get("sentiment_score")
            score_txt = f" · sentiment {float(score):+.2f}" if score is not None else ""
            if n.get("only_mentioned"):
                score_txt = f" · only names {symbol}" + score_txt
            rows.append(
                f'<div class="psx-row" style="align-items:flex-start">'
                f"{sentiment_tag(n.get('sentiment_label'))}<div><div>"
                f"{text(n.get('headline', ''))}</div>{_detail(n)}<div class='psx-muted' "
                f"style='font-size:12px'>{text(n.get('source', ''))} · "
                f"{text(data.format_pkt(n.get('published_at'), '%d %b %Y'))}"
                f"{text(score_txt)}</div></div></div>"
            )
        st.html("".join(rows))
with tab_research:
    inline_help("The newest research when the latest forecast was made.", "sd_research")
    snap_r = data.parse_json(latest.get("research_json")) if latest else {}
    if not snap_r:
        st.caption(
            f"There was no research on {symbol} when the latest forecast was made. "
            "Add a research file from the Research page."
        )
    else:
        keys = [
            ("stance", "Stance"),
            ("outlook_short_term", "Outlook 1-4 weeks"),
            ("risk_score", "Risk"),
            ("weight", "Weight today"),
            ("research_date", "Research date"),
        ]
        cols = st.columns(len(keys))
        for col, (k, lab) in zip(cols, keys, strict=True):
            col.metric(lab, str(snap_r.get(k, "—")))
    st.page_link("views/research.py", label="Open the Research page", icon=":material/menu_book:")

disclaimer()
