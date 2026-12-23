"""Quant lab: KMI-30 pairs scanner and the Oil Money study (Brent, the rupee and the
oil and gas explorers)."""

import pandas as pd
import streamlit as st

from psx_predictor.dashboard import state
from psx_predictor.dashboard.components.help import inline_help, section_title
from psx_predictor.dashboard.components.quant_figures import (
    correlation_heatmap,
    lead_lag_chart,
    lines_chart,
    network_chart,
    spread_chart,
    weights_chart,
)
from psx_predictor.dashboard.components.ui import disclaimer, page_header
from psx_predictor.quant.data import EXPLORATION_SECTOR
from psx_predictor.quant.portfolio import METHODS

page_header(
    "Quant lab",
    "Studies across stocks: which KMI-30 pairs move together, and how the oil and gas "
    "explorers follow Brent and the rupee. Long or flat only, after PSX costs.",
)

cfg = state.get_config()
CHART_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def _pct(v: object) -> str:
    return "—" if v is None or pd.isna(v) else f"{float(v):+.1%}"  # type: ignore[arg-type]


tab_port, tab_pairs, tab_oil, tab_money = st.tabs(
    [
        ":material/pie_chart: Portfolio builder",
        ":material/compare_arrows: Pairs scanner",
        ":material/oil_barrel: Oil Money",
        ":material/account_balance: Smart money test",
    ]
)

with tab_port:
    inline_help(
        "Long-only ways to split money across the KMI-30 by risk, and how each did when "
        "rebalanced monthly.",
        "ql_portfolio",
    )
    o1, o2 = st.columns(2)
    cap = o1.select_slider(
        "Most in any one stock",
        options=[0.05, 0.10, 0.15, 0.20, 0.30],
        value=0.15,
        format_func=lambda v: f"{v:.0%}",
    )
    rebalance = o2.select_slider(
        "Rebalance every",
        options=[5, 21, 63],
        value=21,
        format_func=lambda v: {5: "week", 21: "month", 63: "quarter"}[v],
    )
    with st.spinner("Building portfolios..."):
        pv = state.portfolio_view(cap=cap, rebalance=rebalance)
    if pv.get("error") and "weights" not in pv:
        st.info(f"Not enough price history yet: {pv['error']}")
    else:
        stats = pv["stats"].set_index("method")
        section_title("Today's weights", "ql_weights", level=5)
        shown = st.multiselect(
            "Schemes",
            list(METHODS),
            default=["equal", "min_variance", "risk_parity"],
            format_func=lambda m: METHODS[m],
        ) or ["min_variance"]
        st.plotly_chart(
            weights_chart(pv["weights"], shown, METHODS), width="stretch", config=CHART_CFG
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Scheme": stats["name"],
                    "Volatility a year": stats["volatility"].map("{:.1%}".format),
                    "Diversification": stats["diversification"].round(2),
                    "Effective stocks": stats["effective_stocks"].round(1),
                    "Largest weight": stats["largest_weight"].map("{:.1%}".format),
                    "Largest risk share": stats["largest_risk_share"].map("{:.1%}".format),
                }
            ),
            hide_index=True,
            width="stretch",
        )
        table = pv.get("table")
        if table is not None and not table.empty:
            section_title("How each scheme did, rebalanced", "ql_port_backtest", level=5)
            eq = pv["equity"].rename(columns=METHODS)
            st.plotly_chart(lines_chart(eq, height=300), width="stretch", config=CHART_CFG)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Scheme": table["name"],
                        "Return": table["total_return"].map(_pct),
                        "A year": table["cagr"].map(_pct),
                        "Volatility": table["volatility"].map("{:.1%}".format),
                        "Return / risk": table["return_to_risk"].round(2),
                        "Max drawdown": table["max_drawdown"].map(_pct),
                        "Later 30%": table["later_return"].map(_pct),
                        "Later, equal weight": table["later_bh_return"].map(_pct),
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"From {table['split_date'].iloc[0]} is the later 30%. At each rebalance the "
                "weights use only the year before; PSX costs are paid on every trade."
            )
        net = pv.get("network")
        if net:
            section_title("Which stocks move together", "ql_network", level=5)
            n1, n2 = st.columns([1.1, 1])
            size = pv["weights"]["min_variance"] if "min_variance" in pv["weights"] else None
            n1.plotly_chart(
                network_chart(net["nodes"], net["edges"], size_by=size),
                width="stretch",
                config=CHART_CFG,
            )
            order = list(net["nodes"].sort_values(["cluster", "avg_corr"]).index)
            n2.plotly_chart(
                correlation_heatmap(net["corr"], order), width="stretch", config=CHART_CFG
            )
            groups = net["nodes"].groupby("cluster")
            st.caption(
                f"Average correlation {net['avg_corr']:.2f}. Groups: "
                + "; ".join(f"{', '.join(sorted(g.index))}" for _, g in groups)
                + ". Dot size is the minimum-variance weight."
            )

with tab_pairs:
    inline_help(
        "Pairs of stocks whose price gap keeps returning to normal, tested over two years.",
        "ql_pairs",
    )
    with st.spinner("Testing every pair..."):
        scan = state.pairs_scan()
    if scan.empty:
        st.info("Need at least two stocks with a year or more of prices. Update prices first.")
    else:
        n_pass, n_stable = int(scan["cointegrated"].sum()), int(scan["stable"].sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Pairs tested", f"{len(scan)}")
        c2.metric("Pass at 5%", f"{n_pass}", help=f"About {0.05 * len(scan):.0f} pass by luck")
        c3.metric("Stable (passed before too)", f"{n_stable}")
        only_stable = st.toggle("Show stable pairs only", value=n_stable > 0)
        view = scan[scan["stable"]] if only_stable else scan.head(40)
        table = pd.DataFrame(
            {
                "Pair": view["a"] + " / " + view["b"],
                "Same sector": view["same_sector"].map({True: "yes", False: ""}),
                "Test stat": view["adf_t"].round(2),
                "Passes": [
                    "yes" if c else ("no" if w else "no, leg reverts alone")
                    for c, w in zip(view["cointegrated"], view["legs_wander"], strict=True)
                ],
                "Before": view["prior_adf_t"].round(2),
                "Half-life, sessions": view["half_life"].round(0),
                "Daily corr": view["corr"].round(2),
                "Gap now, sd": view["z_now"].round(1),
            }
        )
        st.dataframe(table, hide_index=True, width="stretch", height=300)
        st.caption(
            "Test stat below −3.34 passes at 5%. With 435 pairs about 22 pass by chance, so "
            "trust only pairs that also passed on the two years before ('Before')."
        )
        if not view.empty:
            options = list(view["a"] + " / " + view["b"])
            pick = st.selectbox("Pair to inspect", options, index=0)
            a, b = pick.split(" / ")
            section_title(f"Gap between {a} and {b}", "ql_pair_rule", level=5)
            from psx_predictor.quant.pairs import pair_backtest

            closes = state.universe_closes()
            try:
                run = pair_backtest(closes[a], closes[b], (a, b))
            except (KeyError, ValueError):
                st.caption("Not enough common history for the pair rule.")
            else:
                s = run.summary()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Pair rule return", _pct(s["total_return"]))
                m2.metric("Holding both", _pct(s["bh_return"]))
                m3.metric(
                    "Later 30%: rule vs both",
                    f"{_pct(s.get('later_return'))} vs {_pct(s.get('later_bh_return'))}",
                )
                m4.metric("Trades, time in market", f"{s['trades']}, {s['exposure']:.0%}")
                st.plotly_chart(
                    spread_chart(run.frame, a=a, b=b), width="stretch", config=CHART_CFG
                )
                eq = run.frame[["equity", "bench_equity"]].rename(
                    columns={"equity": "Pair rule", "bench_equity": "Half in each, held"}
                )
                st.plotly_chart(lines_chart(eq, height=220), width="stretch", config=CHART_CFG)
                st.caption(
                    "When the gap is 2 sd below normal the first stock is cheap, so the rule "
                    "holds it; 2 sd above, it holds the second. It sells when the gap is back "
                    "within 0.5 sd or after 40 sessions. The hedge ratio and gap use only "
                    "past prices. It never shorts."
                )

with tab_oil:
    inline_help(
        "Do Brent crude and USD/PKR move the oil and gas explorers, and does Brent move first?",
        "ql_oil",
    )
    default = tuple(s.symbol for s in cfg.stocks if s.sector == EXPLORATION_SECTOR)
    picked = st.multiselect("Stocks", state.symbols(), default=list(default))
    study = state.oil_study(tuple(picked))
    if study.get("seeded"):
        st.warning(
            "The stored macro history for "
            + ", ".join(study["seeded"])
            + " includes generated placeholder values, so these results mean nothing "
            "until real data is fetched (Pipeline page, macro update)."
        )
    summary = study.get("summary", pd.DataFrame())
    if summary.empty:
        st.info("Not enough overlapping price and macro history. Run the macro update first.")
    else:
        section_title("How closely they move together", "ql_oil_corr", level=5)
        t = pd.DataFrame(
            {
                "Stock": summary["symbol"],
                "Sessions": summary["sessions"],
                "Brent same day": summary["corr_brent"].round(2),
                "Brent day before": summary["corr_brent_lag1"].round(2),
                "Brent weekly": summary["weekly_corr_brent"].round(2),
                "USD/PKR weekly": summary["weekly_corr_usd_pkr"].round(2),
                "Brent in rupees weekly": summary["weekly_corr_brent_pkr"].round(2),
                "Brent leads, p": summary["granger_brent_to_stock_p"].round(3),
                "Stock leads, p": summary["granger_stock_to_brent_p"].round(3),
            }
        )
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption(
            f"From {summary['start'].min()} to {summary['end'].max()}. Brent settles after "
            "the PSX close, so only 'Brent day before' could be traded on. A 'Brent leads' "
            "p below 0.05 means past Brent moves help predict the stock."
        )
        l1, l2 = st.columns(2)
        with l1:
            section_title("Lead-lag", "ql_lead_lag", level=6)
            st.plotly_chart(lead_lag_chart(study["lead_lag"]), width="stretch", config=CHART_CFG)
        with l2:
            section_title("Rolling 1-year correlation with Brent", "ql_rolling", level=6)
            st.plotly_chart(lines_chart(study["rolling"]), width="stretch", config=CHART_CFG)
        runs = study.get("runs", {})
        if runs:
            section_title("Oil Money rule", "ql_oil_rule", level=5)
            rows = []
            for sym, run in runs.items():
                s = run.summary()
                rows.append(
                    {
                        "Stock": sym,
                        "Trades": s["trades"],
                        "In market": f"{s['exposure']:.0%}",
                        "Return": _pct(s["total_return"]),
                        "Buy and hold": _pct(s["bh_return"]),
                        "Later 30%": _pct(s.get("later_return")),
                        "Later buy and hold": _pct(s.get("later_bh_return")),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "Buys the stock when it is 2 sd below the level Brent in rupees implies "
                "(from a trailing 6-month fit on the day-before Brent price), sells when the "
                "gap closes or after 30 sessions."
            )

with tab_money:
    inline_help(
        "Did stocks do better than usual after a high smart money score, and worse after "
        "a low one? Every KMI-30 stock and session, split into the early and later period.",
        "ql_smart_money",
    )
    st.caption(state.test_universe().note)
    test = state.smart_money_test()
    buckets, auc = test["buckets"], test["auc"]
    if buckets.empty:
        st.caption("Not enough price history to test the smart money score.")
    else:
        horizon = st.segmented_control(
            "Horizon",
            [5, 10, 20],
            default=10,
            format_func=lambda h: f"Next {h} sessions",
            key="ql_sm_h",
        ) or 10
        split = auc["split_date"].iloc[0] if not auc.empty else None
        periods = [p for p in ("Later", "Early", "All") if p in set(buckets["period"])]
        cols = st.columns(len(periods))
        for col, period in zip(cols, periods, strict=True):
            sub = buckets[(buckets["period"] == period) & (buckets["horizon"] == horizon)]
            a = auc[(auc["period"] == period) & (auc["horizon"] == horizon)]
            with col, st.container(border=True):
                title = {"Later": "Later period", "Early": "Early period", "All": "All"}[period]
                if split is not None and period != "All":
                    title += f" ({'from' if period == 'Later' else 'before'} {split:%b %Y})"
                st.markdown(f"**{title}**")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Reading": sub["label"],
                            "Sessions": sub["sessions"],
                            "Avg return": sub["avg_return"].map(_pct),
                            "vs usual": sub["excess_vs_usual"].map(_pct),
                            "Rose": sub["hit_rate"].map(lambda v: f"{v:.0%}"),
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
                if not a.empty and pd.notna(a["auc"].iloc[0]):
                    st.caption(f"AUC {float(a['auc'].iloc[0]):.3f} (0.500 means no signal)")
        st.caption(
            "'vs usual' compares each stock with its own average return over the same "
            "horizon, which is what buy-and-hold earned. Windows overlap, so gaps under "
            "about half a percent are noise. Trust only what holds in the later period."
        )

    with st.container(border=True):
        section_title("Futures readings", "ql_futures_test", level=6)
        ft = state.futures_test()
        if ft.empty:
            st.caption("No futures data yet. Run `psx flows update` on the laptop.")
        else:
            h = horizon if buckets is not None and not buckets.empty else 10
            sub = ft[(ft["horizon"] == h) & (ft["reading"] != "AUC basis_z")]
            aucs = ft[(ft["horizon"] == h) & (ft["reading"] == "AUC basis_z")]
            table = sub.pivot_table(
                index="reading", columns="period", values="excess_vs_usual", aggfunc="first"
            )
            counts = sub.pivot_table(
                index="reading", columns="period", values="sessions", aggfunc="first"
            )
            show = pd.DataFrame(index=table.index)
            for period in [p for p in ("Later", "Early", "All") if p in table.columns]:
                show[f"{period} vs usual"] = table[period].map(_pct)
                show[f"{period} sessions"] = counts[period].fillna(0).astype(int)
            st.dataframe(show.reset_index(names="Reading"), hide_index=True, width="stretch")
            if not aucs.empty:
                st.caption(
                    "AUC of the basis for a rise: "
                    + ", ".join(
                        f"{r['period']} {float(r['auc']):.3f}"
                        for _, r in aucs.iterrows()
                        if pd.notna(r["auc"])
                    )
                    + " (0.500 means no signal)."
                )

disclaimer()
