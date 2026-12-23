"""Performance: live track record and calibration of logged predictions, plus backtests."""

import pandas as pd
import streamlit as st

from psx_predictor.backtesting.metrics import calculate_backtest_metrics
from psx_predictor.backtesting.periods import split_summary
from psx_predictor.backtesting.strategies import (
    STRATEGIES,
    WARMUP_SESSIONS,
    compare_strategies,
    run_strategy,
    summarize_comparison,
)
from psx_predictor.backtesting.swing import (
    STRATEGY_NAME as SWING,
)
from psx_predictor.backtesting.swing import (
    SwingStrategyConfig,
    blackout_windows_from_news,
    market_uptrend,
    run_swing_backtest,
)
from psx_predictor.dashboard import data, state
from psx_predictor.dashboard.components.figures import (
    calibration_chart,
    drawdown_chart,
    equity_chart,
)
from psx_predictor.dashboard.components.help import (
    help_button,
    inline_help,
    section_title,
)
from psx_predictor.dashboard.components.ui import disclaimer, kpi_row, page_header
from psx_predictor.dashboard.theme import palette
from psx_predictor.monitoring.calibration import compute_expected_calibration_error
from psx_predictor.predictions.track_record import scoreboard

p = palette()
page_header(
    "Model performance",
    "How the logged predictions turned out, and how simple strategies would have done "
    "after PSX costs.",
)

tab_live, tab_bt = st.tabs(
    [":material/fact_check: Live track record", ":material/science: Backtest a strategy"]
)

# ---- Live track record ----
with tab_live:
    preds = state.predictions()

    # Day by day: each call for one session next to what the stock really did.
    with st.container(border=True):
        section_title("Yesterday's calls vs. today's result", "pf_daily_calls")
        sessions = data.call_sessions(preds)
        if sessions.empty:
            st.caption(
                "No predictions logged yet. The daily run makes calls for the next session."
            )
        else:
            labels = {}
            for _, srow in sessions.iterrows():
                day = pd.Timestamp(srow["target_date"]).strftime("%a %d %b %Y")
                if srow["late"] == srow["calls"]:
                    tag = "made too late, not counted"
                elif srow["scored"] == 0:
                    tag = "not closed yet"
                else:
                    tag = f"{srow['correct']} of {srow['scored']} right"
                labels[str(srow["target_date"])] = f"{day} · {tag}"
            options = list(labels)
            default = data.latest_scored_session(sessions)
            picked = st.selectbox(
                "Session",
                options,
                index=options.index(default) if default in options else 0,
                format_func=lambda d: labels[d],
                key="perf_daily_session",
                help="The trading day the calls were for. Newest first.",
            )
            srow = sessions[sessions["target_date"] == picked].iloc[0]
            called = data.format_pkt(srow["called_on"], "%a %d %b, %H:%M PKT")
            calls = data.session_calls(preds, picked, prices=state.prices)
            n_right = int((calls["Result"] == "Right").sum())
            n_scored = int(calls["Result"].isin(["Right", "Wrong"]).sum())
            n_pending = int((calls["Result"] == "Pending").sum())
            n_late = int((calls["Result"] == "Late").sum())
            parts = [f"Calls made {called} for the {labels[picked].split(' · ')[0]} session."]
            if n_scored:
                parts.append(f"**{n_right} of {n_scored} right ({n_right / n_scored:.0%}).**")
            if n_pending:
                parts.append(
                    f"{n_pending} still pending: they are scored after that day's close comes "
                    "in and the daily run's audit step finishes."
                )
            if n_late:
                parts.append(
                    f"{n_late} made after that market day had opened, so they do not count."
                )
            st.markdown(" ".join(parts))
            newer = sessions[
                (sessions["target_date"] > picked)
                & (sessions["scored"] == 0)
                & (sessions["late"] < sessions["calls"])
            ]
            if not newer.empty and picked == default:
                nxt = pd.Timestamp(newer["target_date"].iloc[-1]).strftime("%a %d %b")
                st.caption(
                    f"Calls for {nxt} are already made. Pick that day above to see them; "
                    "they show as Pending until it closes."
                )

            def _result_color(v: object) -> str:
                return {
                    "Right": f"color: {p.up}; font-weight: 600",
                    "Wrong": f"color: {p.down}; font-weight: 600",
                }.get(str(v), f"color: {p.muted}")

            def _went_color(v: object) -> str:
                return {"Up": f"color: {p.up}", "Down": f"color: {p.down}"}.get(
                    str(v), f"color: {p.muted}"
                )

            def _call_color(v: object) -> str:
                return {"BUY": f"color: {p.up}", "SELL": f"color: {p.down}"}.get(
                    str(v), f"color: {p.muted}"
                )

            shown = calls.copy()
            shown["Chance of UP"] = shown["Chance of UP"] * 100
            st.dataframe(
                shown.style.map(_result_color, subset=["Result"])
                .map(_went_color, subset=["Went"])
                .map(_call_color, subset=["Call"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "Chance of UP": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=100.0, format="%.0f%%"
                    ),
                    "Previous close": st.column_config.NumberColumn(format="%.2f"),
                    "Close": st.column_config.NumberColumn(format="%.2f"),
                    "Actual move": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )
    st.write("")

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        window = (
            st.segmented_control(
                "Window",
                ["30 days", "90 days", "All time", "New model"],
                default="90 days",
                label_visibility="collapsed",
                key="perf_window",
            )
            or "90 days"
        )
        help_button("pf_window")
    days = {"30 days": 30, "90 days": 90}.get(window)
    res = data.resolved_predictions(preds)
    if window == "New model" and not res.empty:
        res = res[res["model_name"].astype(str).str.startswith("Shared")]
    if days and not res.empty:
        cutoff = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        res = res[res["target_date"].astype(str) >= cutoff]

    if res.empty:
        st.info(
            "No scored predictions in this window yet. Predictions are scored once the "
            "target session's close is in the price data (the daily run's audit step)."
        )
    else:
        probs = res["up_probability"].astype(float).to_numpy()
        actual = res["actual_up"].to_numpy(dtype=float)
        ece = compute_expected_calibration_error(probs, actual)
        board = scoreboard(res)
        edge = board.edge
        brier, base_brier = float(board.brier or 0.0), float(board.base_brier or 0.0)
        st.markdown(
            f"**{board.verdict}** {board.scored} predictions over {board.days} market days, "
            f"counting one per stock per day made before the open."
        )
        kpi_row(
            [
                (
                    "Hit rate",
                    f"{board.hit_rate:.1%}" if board.hit_rate is not None else "—",
                    f"{board.directional} BUY and SELL calls",
                    "muted" if edge is None else "up" if edge > 0 else "down",
                ),
                (
                    "Simple rule",
                    f"{board.rule_rate:.1%}" if board.rule_rate is not None else "—",
                    f"{board.rule_label}, same days" if board.rule else "No calls yet",
                    "muted",
                ),
                (
                    "Brier score",
                    f"{brier:.3f}",
                    f"To beat: {base_brier:.3f}",
                    "up" if brier < base_brier else "down",
                ),
                (
                    "Calibration error",
                    f"{ece:.3f}",
                    "Gap between stated and real odds",
                    "up" if ece < 0.05 else "warn" if ece < 0.10 else "down",
                ),
            ],
            ["pf_hit_rate", "pf_rule", "pf_brier", "pf_ece"],
        )
        st.write("")
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            with st.container(border=True):
                section_title("Are the probabilities honest?", "pf_calibration")
                st.caption(
                    "When the model says 60% UP, the stock should rise about 60% of the "
                    "time. Points near the dotted line mean it is well calibrated."
                )
                st.plotly_chart(
                    calibration_chart(res), width="stretch", config={"displayModeBar": False}
                )
        with c2:
            with st.container(border=True):
                section_title("Track record by stock", "pf_track_record")
                rec = data.track_record(res)
                table = rec.rename(
                    columns={
                        "symbol": "Stock",
                        "predictions": "Scored",
                        "calls": "BUY/SELL",
                        "hit_rate": "Hit rate",
                        "rule_rate": "Simple rule",
                        "brier": "Brier",
                        "last_target": "Last scored",
                    }
                )
                table[["Hit rate", "Simple rule"]] = table[["Hit rate", "Simple rule"]] * 100
                st.dataframe(
                    table,
                    hide_index=True,
                    height=38 + 35 * len(table),
                    width="stretch",
                    column_config={
                        "Hit rate": st.column_config.ProgressColumn(
                            min_value=0.0, max_value=100.0, format="%.0f%%"
                        ),
                        "Simple rule": st.column_config.NumberColumn(format="%.0f%%"),
                        "Brier": st.column_config.NumberColumn(format="%.3f"),
                    },
                )
                st.download_button(
                    "Export scored predictions",
                    res.to_csv(index=False).encode("utf-8"),
                    file_name="psx_scored_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )


def _period_table(
    strategy_curve: pd.DataFrame,
    bench_curve: pd.DataFrame,
    cash: float,
    entry_dates: list,  # type: ignore[type-arg]
) -> None:
    """Early vs later period, strategy against buy-and-hold over the same sessions."""
    p = split_summary(strategy_curve, bench_curve, cash, trade_entry_dates=entry_dates)
    with st.container(border=True):
        section_title("Early vs later period", "bt_periods", level=6)
        if not p:
            st.caption("Not enough sessions to split the backtest into two periods.")
            return
        first = str(pd.to_datetime(strategy_curve["trade_date"]).dt.date.iloc[0])
        last = str(pd.to_datetime(strategy_curve["trade_date"]).dt.date.iloc[-1])
        table = pd.DataFrame(
            [
                {
                    "Period": "Early (rules tuned here)",
                    "Sessions": f"{first} to before {p['split_date']}",
                    "Strategy": p["early_return"] * 100,
                    "Buy and hold": p["early_bh_return"] * 100,
                    "Trades": p["early_trades"],
                },
                {
                    "Period": "Later (the honest test)",
                    "Sessions": f"{p['split_date']} to {last}",
                    "Strategy": p["later_return"] * 100,
                    "Buy and hold": p["later_bh_return"] * 100,
                    "Trades": p["later_trades"],
                },
            ]
        )
        pct = st.column_config.NumberColumn(format="%+.1f%%")
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={"Strategy": pct, "Buy and hold": pct},
        )
        verdict = "beat" if p["later_beats_bh"] else "did not beat"
        st.caption(f"In the later period the strategy {verdict} buy-and-hold.")


def _swing_inputs(sym: str) -> tuple[list, object]:  # type: ignore[type-arg]
    """Results/dividend blackout windows for `sym` and the KSE-100 trend filter."""
    news = state.news(None, 100_000)
    return blackout_windows_from_news(news, sym), market_uptrend(state.macro())


@st.cache_data(ttl=600, show_spinner="Backtesting every strategy on every stock…")
def _comparison(cash: float, rf: float) -> pd.DataFrame:
    """Every library strategy and the swing strategy on every stock."""

    def swing_inputs(sym: str) -> dict:  # type: ignore[type-arg]
        w, mk = _swing_inputs(sym)
        return {"blackout_windows": w, "market_filter": mk}

    universe = state.test_universe()
    return compare_strategies(
        universe.prices,
        initial_cash=cash,
        risk_free_rate=rf,
        swing_inputs=swing_inputs,
        membership=universe.membership,
    )


@st.cache_data(ttl=300, show_spinner="Backtesting every stock…")
def _universe_table(cfg: SwingStrategyConfig, cash: float, rf: float) -> list[dict]:  # type: ignore[type-arg]
    """One summary row per stock with enough history, for the same swing rules."""
    rows = []
    universe = state.test_universe()
    for other, px in universe.prices.items():
        if len(px) < cfg.trend_sma + 30:
            continue
        w, mk = _swing_inputs(other)
        r = run_swing_backtest(
            px,
            other,
            config=cfg,
            initial_cash=cash,
            blackout_windows=w,
            market_filter=mk,  # type: ignore[arg-type]
            risk_free_rate=rf,
            in_index=universe.membership.get(other),
        )
        s = r.summary()
        p = r.periods()
        rows.append(
            {
                "Stock": other,
                "Trades": s["trades"],
                "Win rate": s["win_rate"] * 100,
                "Avg R": s["avg_r"],
                "Return": s["total_return"] * 100,
                "Max drawdown": s["max_drawdown"] * 100,
                "Buy and hold": s["bh_return"] * 100,
                "B&H drawdown": s["bh_max_drawdown"] * 100,
                "Later return": p.get("later_return", float("nan")) * 100,
                "Later B&H": p.get("later_bh_return", float("nan")) * 100,
            }
        )
    return rows


def render_swing(
    sym: str, df: pd.DataFrame, cfg: SwingStrategyConfig, cash: float, rf: float
) -> None:
    """KPIs, equity, trades and an all-stocks table for the swing strategy."""
    windows, mkt = _swing_inputs(sym)
    res = run_swing_backtest(
        df,
        sym,
        config=cfg,
        initial_cash=cash,
        blackout_windows=windows,
        market_filter=mkt,  # type: ignore[arg-type]
        risk_free_rate=rf,
    )
    m, mb = res.metrics, res.benchmark_metrics
    diff = (m.total_return - mb.total_return) * 100
    kpi_row(
        [
            (
                "Total return",
                f"{m.total_return:+.1%}",
                f"Buy and hold {mb.total_return:+.1%}",
                "up" if m.total_return > 0 else "down",
            ),
            (
                "Win rate",
                f"{m.win_rate:.0%}",
                f"{m.total_trades} closed trades",
                "up" if m.win_rate >= 0.5 else "muted",
            ),
            (
                "Average trade",
                f"{res.avg_r:+.2f}R",
                "Profit in units of risk",
                "up" if res.avg_r > 0 else "down",
            ),
            (
                "Max drawdown",
                f"{-abs(m.max_drawdown):.1%}",
                f"Buy and hold {-abs(mb.max_drawdown):.1%}",
                "down",
            ),
            ("Time in market", f"{res.exposure:.0%}", "Sessions holding shares", "muted"),
            (
                "vs buy and hold",
                f"{diff:+.1f} pts",
                "Return difference",
                "up" if diff > 0 else "down",
            ),
        ],
        [
            "bt_total_return",
            "bt_win_rate",
            "bt_avg_r",
            "bt_max_drawdown",
            "bt_exposure",
            "bt_vs_bh",
        ],
    )
    for note in res.notes:
        st.caption(f":material/info: {note}")
    st.write("")
    _period_table(
        res.simulation.equity_curve,
        res.benchmark.equity_curve,
        cash,
        [t.entry_date for t in res.trades],
    )
    with st.container(border=True):
        section_title(f"{sym} · portfolio value", "bt_equity")
        st.plotly_chart(
            equity_chart(res.simulation.equity_curve, res.benchmark.equity_curve, SWING),
            width="stretch",
        )
        section_title("Drawdown", "bt_drawdown", level=6)
        st.plotly_chart(
            drawdown_chart(res.simulation.equity_curve),
            width="stretch",
            config={"displayModeBar": False},
        )

    trades = pd.DataFrame(
        [
            {
                "Entry": str(t.entry_date),
                "Exit": str(t.exit_date) if t.exit_date is not None else "Open",
                "Shares": t.shares,
                "Entry (PKR)": t.entry_price,
                "Stop (PKR)": t.stop_price,
                "Avg exit (PKR)": t.exit_price,
                "Sessions": t.sessions_held,
                "P&L (PKR)": t.pnl,
                "R": t.r_multiple,
                "Exit reason": t.exit_reason or "Still open",
            }
            for t in res.trades
        ]
    )
    with st.expander(f"Trades ({len(trades)})"):
        inline_help("One row per position, from entry to final exit.", "bt_trades")
        if trades.empty:
            st.caption("No setups met every rule in this period.")
        else:
            st.dataframe(
                trades,
                hide_index=True,
                width="stretch",
                column_config={
                    "Entry (PKR)": st.column_config.NumberColumn(format="%.2f"),
                    "Stop (PKR)": st.column_config.NumberColumn(format="%.2f"),
                    "Avg exit (PKR)": st.column_config.NumberColumn(format="%.2f"),
                    "P&L (PKR)": st.column_config.NumberColumn(format="localized"),
                    "R": st.column_config.NumberColumn(format="%+.2f"),
                },
            )
            st.download_button(
                "Export trades",
                trades.to_csv(index=False).encode("utf-8"),
                file_name=f"{sym}_swing_trades.csv",
                mime="text/csv",
                icon=":material/download:",
            )

    with st.expander(":material/table_chart: Same rules on every stock"):
        inline_help("The same settings replayed on every stock with enough history.", "bt_universe")
        rows = _universe_table(cfg, cash, rf)
        st.caption(state.test_universe().note)
        if rows:
            pct = st.column_config.NumberColumn(format="%+.1f%%")
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "Win rate": st.column_config.NumberColumn(format="%.0f%%"),
                    "Avg R": st.column_config.NumberColumn(format="%+.2f"),
                    "Return": pct,
                    "Max drawdown": pct,
                    "Buy and hold": pct,
                    "B&H drawdown": pct,
                    "Later return": pct,
                    "Later B&H": pct,
                },
            )
        else:
            st.caption("No stock has enough price history yet.")


# ---- Backtest ----
with tab_bt:
    with st.container(border=True):
        section_title("Backtest settings", "bt_settings", level=6)
        c_sym, c_strat, c_cash, c_rf = st.columns([1, 2.6, 1.1, 1.1], vertical_alignment="bottom")
        syms = state.symbols()
        sym = c_sym.selectbox(
            "Stock",
            syms,
            index=syms.index(state.selected_symbol()) if state.selected_symbol() in syms else 0,
        )
        strategy = (
            c_strat.selectbox(
                "Strategy",
                [SWING, *(x.name for x in STRATEGIES.values())],
                key="bt_strategy",
                help="Swing pullback, or a strategy from the quant-trading library. "
                "Every one is compared with buy and hold over the same sessions.",
            )
            or SWING
        )
        cash = c_cash.number_input(
            "Starting cash (PKR)", min_value=50_000, value=1_000_000, step=50_000
        )
        rf = c_rf.slider(
            "Risk-free rate",
            0.0,
            0.30,
            0.12,
            0.01,
            format="%.2f",
            help="Annual, used for the Sharpe ratio",
        )

    swing_cfg = SwingStrategyConfig()
    if strategy == SWING:
        with st.expander(":material/tune: Swing rules", expanded=False):
            inline_help("What each rule does.", "bt_swing_rules")
            st.caption(
                "Buy pullbacks in an uptrend: close above SMA 200, EMA 20 above EMA 50 and "
                "ADX above the minimum. The low touches EMA 20 or the middle Bollinger band "
                "while RSI dips into the zone, then the stock closes back up with MACD rising "
                "and volume above normal. Orders fill at the next open. Stop at ATR x the "
                "multiple, sell half at the profit target, trail the rest with Supertrend."
            )
            r1, r2, r3, r4 = st.columns(4)
            adx_min = r1.slider("ADX minimum", 10, 35, 20)
            rsi_zone = r2.slider("RSI pullback zone", 25, 65, (40, 50))
            rel_vol = r3.slider("Relative volume", 0.5, 2.5, 1.2, 0.1)
            risk_pct = r4.slider("Risk per trade", 0.5, 3.0, 1.0, 0.25, format="%.2f%%")
            r5, r6, r7, r8 = st.columns(4)
            atr_mult = r5.slider("Stop (x ATR)", 1.0, 3.0, 1.5, 0.25)
            target_r = r6.slider("Take half at (R)", 1.0, 4.0, 2.0, 0.5)
            trail = r7.selectbox("Trail the rest with", ["Supertrend", "EMA 20"])
            max_hold = r8.number_input(
                "Time stop (sessions)",
                min_value=0,
                max_value=60,
                value=0,
                help="Sell after this many sessions. 0 turns it off.",
            )
            use_mkt = st.toggle(
                "KSE-100 above SMA 50",
                value=True,
                help="Skipped automatically until there is enough KSE-100 history.",
            )
            swing_cfg = SwingStrategyConfig(
                adx_min=float(adx_min),
                rsi_low=float(rsi_zone[0]),
                rsi_high=float(rsi_zone[1]),
                min_rel_volume=float(rel_vol),
                risk_per_trade=float(risk_pct) / 100.0,
                atr_stop_mult=float(atr_mult),
                take_profit_r=float(target_r),
                trail="supertrend" if trail == "Supertrend" else "ema20",
                use_market_filter=bool(use_mkt),
                max_hold_sessions=int(max_hold),
            )

    df = state.prices(sym)
    if strategy == SWING:
        if len(df) < swing_cfg.trend_sma + 30:
            st.warning(
                f"The swing strategy needs at least {swing_cfg.trend_sma + 30} sessions of "
                f"prices for {sym} (have {len(df)})."
            )
        else:
            render_swing(sym, df, swing_cfg, float(cash), float(rf))
    elif len(df) <= WARMUP_SESSIONS + 20:
        st.warning(
            f"Library strategies need more than {WARMUP_SESSIONS + 20} sessions of prices for "
            f"{sym} (have {len(df)}); the first {WARMUP_SESSIONS} only warm up the indicators."
        )
    else:
        lib_run = run_strategy(df, strategy, sym, float(cash), float(rf))
        st.caption(f":material/rule: {lib_run.strategy.description}")
        for note in lib_run.notes:
            st.caption(f":material/info: {note}")
        result, bench = lib_run.simulation, lib_run.benchmark
        m = calculate_backtest_metrics(result=result, risk_free_rate=float(rf))
        mb = calculate_backtest_metrics(result=bench, risk_free_rate=float(rf))
        diff = (m.total_return - mb.total_return) * 100
        kpi_row(
            [
                (
                    "Total return",
                    f"{m.total_return:+.1%}",
                    "After costs",
                    "up" if m.total_return > 0 else "down",
                ),
                ("CAGR", f"{m.cagr:+.1%}", "Per year", "muted"),
                ("Sharpe ratio", f"{m.sharpe_ratio:.2f}", f"Risk-free {rf:.0%}", "muted"),
                ("Max drawdown", f"{-abs(m.max_drawdown):.1%}", "Worst fall from a peak", "down"),
                ("Win rate", f"{m.win_rate:.0%}", f"{m.total_trades} trades", "muted"),
                (
                    "vs buy and hold",
                    f"{diff:+.1f} pts",
                    "Return difference",
                    "up" if diff > 0 else "down",
                ),
            ],
            [
                "bt_total_return",
                "bt_cagr",
                "bt_sharpe",
                "bt_max_drawdown",
                "bt_win_rate",
                "bt_vs_bh",
            ],
        )
        st.write("")
        _period_table(
            result.equity_curve,
            bench.equity_curve,
            float(cash),
            [t.trade_date for t in result.trades if str(getattr(t.side, "value", t.side)) == "BUY"],
        )
        with st.container(border=True):
            section_title(f"{sym} · portfolio value", "bt_equity")
            st.plotly_chart(
                equity_chart(result.equity_curve, bench.equity_curve, strategy), width="stretch"
            )
            section_title("Drawdown", "bt_drawdown", level=6)
            st.plotly_chart(
                drawdown_chart(result.equity_curve),
                width="stretch",
                config={"displayModeBar": False},
            )
        trades = pd.DataFrame(
            [
                {
                    "Date": str(t.trade_date),
                    "Side": str(t.side.value if hasattr(t.side, "value") else t.side),
                    "Shares": t.shares,
                    "Price (PKR)": t.price,
                    "Costs (PKR)": t.cost,
                    "Net value (PKR)": t.net_value,
                }
                for t in result.trades
            ]
        )
        with st.expander(f"Trades ({len(trades)})"):
            inline_help("Every buy and sell the replay made.", "bt_trades")
            if trades.empty:
                st.caption("No trades in this period.")
            else:
                st.dataframe(
                    trades,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Price (PKR)": st.column_config.NumberColumn(format="%.2f"),
                        "Costs (PKR)": st.column_config.NumberColumn(format="%.2f"),
                        "Net value (PKR)": st.column_config.NumberColumn(format="localized"),
                    },
                )
                st.download_button(
                    "Export trades",
                    trades.to_csv(index=False).encode("utf-8"),
                    file_name=f"{sym}_trades.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

    st.write("")
    with st.container(border=True):
        section_title("Compare all strategies", "bt_compare")
        st.caption(
            "Every library strategy and the swing pullback on every stock, after PSX costs, "
            "next to buy and hold. Takes about a minute the first time."
        )
        if st.button("Run the comparison", icon=":material/compare_arrows:", key="bt_cmp_run"):
            st.session_state["compare_all_on"] = True
        if st.session_state.get("compare_all_on"):
            cmp_rows = _comparison(float(cash), float(rf))
            if cmp_rows.empty:
                st.caption("No stock has enough price history yet.")
            else:
                st.caption(state.test_universe().note)
                summ = summarize_comparison(cmp_rows)
                view = pd.DataFrame(
                    {
                        "Strategy": summ["strategy"],
                        "Return": summ["total_return"] * 100,
                        "Buy and hold": summ["bh_return"] * 100,
                        "Later return": summ["later_return"] * 100,
                        "Later B&H": summ["later_bh_return"] * 100,
                        "Later vs B&H": summ["later_excess"] * 100,
                        "Beat B&H later": [
                            f"{int(a)} of {int(b)}"
                            for a, b in zip(
                                summ["later_beats_bh"], summ["later_stocks"], strict=True
                            )
                        ],
                        "Win rate": summ["win_rate"] * 100,
                        "Max drawdown": summ["max_drawdown"] * 100,
                        "In market": summ["exposure"] * 100,
                        "Trades": summ["trades"],
                    }
                )
                pct = st.column_config.NumberColumn(format="%+.1f%%")
                st.dataframe(
                    view,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Return": pct,
                        "Buy and hold": pct,
                        "Later return": pct,
                        "Later B&H": pct,
                        "Later vs B&H": pct,
                        "Max drawdown": pct,
                        "Win rate": st.column_config.NumberColumn(format="%.0f%%"),
                        "In market": st.column_config.NumberColumn(format="%.0f%%"),
                        "Trades": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
                st.download_button(
                    "Export per-stock results",
                    cmp_rows.to_csv(index=False).encode("utf-8"),
                    file_name="strategy_comparison.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

disclaimer()
