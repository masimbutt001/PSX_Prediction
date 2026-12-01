"""`psx quant ...`: Monte Carlo risk, pairs, Oil Money and expected moves (Phase 3)."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

import pandas as pd
import typer
from rich import box
from rich.console import Console
from rich.table import Table

from psx_predictor.config.loader import load_config
from psx_predictor.storage.paths import get_storage_paths

quant_app = typer.Typer(
    help="Quant studies: Monte Carlo risk, pairs scanner, Oil Money, expected moves",
    no_args_is_help=True,
)
console = Console()


def _pct(v: Any, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    return f"{v:+.1%}" if signed else f"{v:.1%}"


def _num(v: Any, fmt: str = ".2f") -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    return format(v, fmt)


def _setup(symbol: Optional[str], all_symbols: bool) -> tuple[Any, dict[str, Path], list[str]]:
    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    if symbol and not all_symbols:
        return cfg, paths, [s.strip().upper() for s in symbol.split(",") if s.strip()]
    return cfg, paths, [s.symbol for s in cfg.stocks]


def _report(paths: dict[str, Path], name: str, frame: pd.DataFrame) -> Path:
    out_dir = paths["reports"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    frame.to_csv(out, index=False)
    return out


def _table(title: str, columns: list[str]) -> Table:
    t = Table(title=title, box=box.ROUNDED)
    for i, col in enumerate(columns):
        t.add_column(col, justify="left" if i == 0 else "right")
    return t


@quant_app.command("risk")
def risk_cmd(
    symbol: Annotated[
        Optional[str], typer.Option("--symbol", "-s", help="Stock(s), comma separated")
    ] = None,
    all_symbols: Annotated[bool, typer.Option("--all", help="Every stock in the universe")] = False,
    horizon: Annotated[int, typer.Option(help="Sessions ahead (21 = about a month)")] = 21,
    n_paths: Annotated[int, typer.Option("--paths", help="Simulated paths")] = 5000,
    check: Annotated[
        bool, typer.Option("--check", help="Also test how often past VaR forecasts were breached")
    ] = False,
) -> None:
    """Monte Carlo risk cone, 1-month VaR and the volatility regime per stock."""
    from psx_predictor.quant.data import load_closes
    from psx_predictor.quant.risk import monte_carlo_cone, realised_vol, var_backtest

    _, paths, symbols = _setup(symbol, all_symbols or not symbol)
    closes = load_closes(paths, symbols)
    if not closes:
        console.print("[bold red]No processed prices found.[/bold red]")
        raise typer.Exit(code=1)
    rows = []
    with console.status(f"Simulating {len(closes)} stock(s)..."):
        for sym, c in closes.items():
            try:
                cone = monte_carlo_cone(c, horizon=horizon, n_paths=n_paths)
            except ValueError:
                continue
            row = {"symbol": sym, **cone.summary()}
            vol = realised_vol(c)
            row.update({k: vol.get(k) for k in ("vol_short", "vol_1y", "percentile", "regime")})
            if check:
                bt = var_backtest(c, horizon=horizon)
                row.update(var_windows=bt["windows"], var_breach_rate=bt["breach_rate"])
            rows.append(row)
    if not rows:
        console.print("[bold red]Not enough price history (60+ sessions) for any stock.[/bold red]")
        raise typer.Exit(code=1)
    frame = pd.DataFrame(rows)
    cols = [
        "Stock",
        "Last",
        "5% low",
        "Median",
        "95% high",
        "VaR 95%",
        "CVaR 95%",
        "Chance up",
        "Vol now",
        "Vol 1y",
        "Regime",
    ]
    if check:
        cols.append("VaR breached")
    t = _table(f"Next {horizon} sessions: simulated range and risk", cols)
    for r in rows:
        cells = [
            r["symbol"],
            _num(r["last_price"]),
            _num(r["low_5"]),
            _num(r["median_price"]),
            _num(r["high_95"]),
            _pct(r["var_95"]),
            _pct(r["cvar_95"]),
            _pct(r["prob_up"]),
            _pct(r["vol_short"]),
            _pct(r["vol_1y"]),
            str(r.get("regime") or "-"),
        ]
        if check:
            cells.append(f"{_pct(r['var_breach_rate'])} of {r['var_windows']}")
        t.add_row(*cells)
    console.print(t)
    console.print(
        "VaR 95%: a loss over the period this large or worse happened in 5% of simulated "
        "paths. Paths resample 5-session blocks of the last two years of daily returns, "
        "capped at PSX's 10% daily limit."
    )
    if check:
        console.print("A well-calibrated 95% VaR is breached about 5% of the time.")
    if len(rows) > 1:
        console.print(f"Saved {_report(paths, 'risk_summary.csv', frame)}")


@quant_app.command("pairs")
def pairs_cmd(
    lookback: Annotated[int, typer.Option(help="Sessions used for the test")] = 504,
    top: Annotated[int, typer.Option(help="Rows to show")] = 15,
    backtest: Annotated[
        bool, typer.Option("--backtest", help="Run the long-only pair rule on the top pairs")
    ] = False,
    oos_from: Annotated[
        Optional[datetime.datetime],
        typer.Option("--oos-from", formats=["%Y-%m-%d"], help="Start of the later period"),
    ] = None,
) -> None:
    """Scan every KMI-30 pair for prices that keep returning to a stable gap."""
    from psx_predictor.quant.data import load_closes
    from psx_predictor.quant.pairs import pair_backtest, scan_pairs

    cfg, paths, symbols = _setup(None, True)
    closes = load_closes(paths, symbols)
    if len(closes) < 2:
        console.print("[bold red]Need processed prices for at least two stocks.[/bold red]")
        raise typer.Exit(code=1)
    sectors = {s.symbol: s.sector for s in cfg.stocks}
    with console.status(f"Testing {len(closes) * (len(closes) - 1) // 2} pairs..."):
        scan = scan_pairs(closes, lookback=lookback, sectors=sectors)
    if scan.empty:
        console.print("[bold red]Not enough common history for any pair.[/bold red]")
        raise typer.Exit(code=1)
    n_pass = int(scan["cointegrated"].sum())
    n_stable = int(scan["stable"].sum())
    t = _table(
        f"Strongest pairs ({n_pass} of {len(scan)} pass at 5%, {n_stable} also passed before)",
        [
            "Pair",
            "Sectors",
            "Test stat",
            "Passes",
            "Before",
            "Stable",
            "Half-life",
            "Corr",
            "Gap now",
        ],
    )
    for _, r in scan.head(top).iterrows():
        sec = r["sector_a"] if r["same_sector"] else f"{r['sector_a']} / {r['sector_b']}"
        t.add_row(
            f"{r['a']} / {r['b']}",
            sec,
            _num(r["adf_t"]),
            "yes" if r["cointegrated"] else ("no" if r["legs_wander"] else "no, leg reverts alone"),
            _num(r["prior_adf_t"]),
            "yes" if r["stable"] else "no",
            _num(r["half_life"], ".0f"),
            _num(r["corr"]),
            f"{r['z_now']:+.1f} sd",
        )
    console.print(t)
    expected = 0.05 * len(scan)
    console.print(
        f"About {expected:.0f} of {len(scan)} pairs would pass at 5% by chance alone, so only "
        "'Stable' pairs (also passed on the two years before) are worth a look. 'Leg reverts "
        "alone': one stock swings around a flat level by itself, so the test says nothing "
        "about the pair."
    )
    console.print(f"Saved {_report(paths, 'pairs_scan.csv', scan)}")
    if not backtest:
        return
    picks = scan[scan["stable"]]
    if picks.empty:
        picks = scan[scan["cointegrated"]].head(top)
    rows = []
    split = oos_from.date() if oos_from else None
    for _, r in picks.head(top).iterrows():
        try:
            run = pair_backtest(closes[r["a"]], closes[r["b"]], (r["a"], r["b"]), split_date=split)
        except ValueError:
            continue
        rows.append(run.summary())
    if not rows:
        console.print("[yellow]No pair had enough history for the pair rule.[/yellow]")
        return
    res = pd.DataFrame(rows)
    t2 = _table(
        "Long-only pair rule vs holding both (after PSX costs)",
        ["Pair", "Trades", "In market", "Return", "Both held", "Later", "Later both", "Max DD"],
    )
    for r in rows:
        t2.add_row(
            f"{r['a']} / {r['b']}",
            str(r["trades"]),
            _pct(r["exposure"]),
            _pct(r["total_return"], True),
            _pct(r["bh_return"], True),
            _pct(r.get("later_return"), True),
            _pct(r.get("later_bh_return"), True),
            _pct(r["max_drawdown"], True),
        )
    console.print(t2)
    beat = int(res["later_beats_bh"].fillna(False).astype(bool).sum())
    console.print(f"Later period: the rule beat holding both on {beat} of {len(res)} pairs.")
    console.print(f"Saved {_report(paths, 'pairs_backtest.csv', res)}")


@quant_app.command("oil")
def oil_cmd(
    symbols: Annotated[
        Optional[str],
        typer.Option("--symbols", help="Stocks to study (default: the oil and gas explorers)"),
    ] = None,
    max_lag: Annotated[int, typer.Option(help="Lags for lead-lag and Granger tests")] = 5,
    oos_from: Annotated[
        Optional[datetime.datetime],
        typer.Option("--oos-from", formats=["%Y-%m-%d"], help="Start of the later period"),
    ] = None,
) -> None:
    """Oil Money: how OGDC, PPL and MARI move with Brent and the rupee."""
    from psx_predictor.quant.data import (
        EXPLORATION_SECTOR,
        load_closes,
        load_macro,
        raw_macro_file,
    )
    from psx_predictor.quant.oil_money import (
        oil_money_backtest,
        oil_money_study,
        seeded_indicators,
    )

    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        syms = [s.symbol for s in cfg.stocks if s.sector == EXPLORATION_SECTOR]
    macro = load_macro(paths)
    if macro.empty:
        console.print("[bold red]No macro data. Run `psx macro update` first.[/bold red]")
        raise typer.Exit(code=1)
    seeded = seeded_indicators(raw_macro_file(paths))
    if seeded:
        console.print(
            f"[bold yellow]Warning: stored macro history for {', '.join(seeded)} includes "
            "generated placeholder values, so results on those series mean nothing until "
            "real data is fetched.[/bold yellow]"
        )
    closes = load_closes(paths, syms)
    study = oil_money_study(closes, macro, max_lag=max_lag)
    summary = study["summary"]
    if summary.empty:
        console.print("[bold red]Not enough overlapping price and macro history.[/bold red]")
        raise typer.Exit(code=1)
    t = _table(
        "Daily return correlation with Brent and the rupee",
        [
            "Stock",
            "Sessions",
            "Brent",
            "Brent (yday)",
            "Brent weekly",
            "USD/PKR",
            "Brent in PKR weekly",
            "Beta Brent (yday)",
            "t",
            "Brent leads p",
            "Stock leads p",
        ],
    )
    for _, r in summary.iterrows():
        t.add_row(
            r["symbol"],
            str(r["sessions"]),
            _num(r["corr_brent"]),
            _num(r["corr_brent_lag1"]),
            _num(r["weekly_corr_brent"]),
            _num(r["corr_usd_pkr"]),
            _num(r["weekly_corr_brent_pkr"]),
            _num(r.get("beta_brent_lag1"), ".3f"),
            _num(r.get("t_brent_lag1"), ".1f"),
            _num(r["granger_brent_to_stock_p"], ".3f"),
            _num(r["granger_stock_to_brent_p"], ".3f"),
        )
    console.print(t)
    console.print(
        f"Data from {summary['start'].min()} to {summary['end'].max()}. 'Brent (yday)' "
        "pairs today's stock move with Brent's move the day before, which is the only "
        "Brent move known at the PSX close. 'Brent leads p' below 0.05 means past Brent "
        "moves help predict the stock (Granger test)."
    )
    lead = study["lead_lag"]
    if not lead.empty:
        piv = lead.pivot(index="symbol", columns="lag", values="corr")
        t3 = _table(
            "Lead-lag: correlation with Brent shifted by lag (positive = Brent first)",
            ["Stock", *[f"{c:+d}" for c in piv.columns]],
        )
        for sym, r in piv.iterrows():
            t3.add_row(str(sym), *[_num(v) for v in r.to_numpy()])
        console.print(t3)
    split = oos_from.date() if oos_from else None
    runs = []
    for sym, c in closes.items():
        try:
            runs.append(oil_money_backtest(c, macro, sym, split_date=split).summary())
        except ValueError:
            continue
    if runs:
        t4 = _table(
            "Oil Money rule: buy when the stock is 2 sd below its Brent-in-PKR level",
            ["Stock", "Trades", "In market", "Return", "Buy and hold", "Later", "Later B&H"],
        )
        for r in runs:
            t4.add_row(
                r["a"],
                str(r["trades"]),
                _pct(r["exposure"]),
                _pct(r["total_return"], True),
                _pct(r["bh_return"], True),
                _pct(r.get("later_return"), True),
                _pct(r.get("later_bh_return"), True),
            )
        console.print(t4)
    out = (
        summary.merge(
            pd.DataFrame(runs).rename(columns={"a": "symbol"}).drop(columns=["b"], errors="ignore"),
            on="symbol",
            how="left",
            suffixes=("", "_rule"),
        )
        if runs
        else summary
    )
    console.print(f"Saved {_report(paths, 'oil_money.csv', out)}")


@quant_app.command("results-move")
def results_move_cmd(
    symbol: Annotated[
        Optional[str], typer.Option("--symbol", "-s", help="Stock(s), comma separated")
    ] = None,
    window: Annotated[int, typer.Option(help="Sessions from the notice")] = 3,
) -> None:
    """Expected move around results: past results moves vs ordinary moves vs today's volatility."""
    from psx_predictor.quant.data import load_closes, load_news
    from psx_predictor.quant.events import expected_move, results_dates

    _, paths, symbols = _setup(symbol, not symbol)
    closes = load_closes(paths, symbols)
    news = load_news(paths)
    rows = []
    for sym, c in closes.items():
        em = expected_move(c, results_dates(news, sym), window=window)
        if em:
            rows.append({"symbol": sym, **{k: v for k, v in em.items() if k != "moves"}})
    if not rows:
        console.print("[bold red]No processed prices found.[/bold red]")
        raise typer.Exit(code=1)
    t = _table(
        f"Expected move over {window} sessions from a results notice",
        ["Stock", "Last", "From vol now", "Typical", "Results", "Rs", "x typical", "Notices", "Up"],
    )
    for r in rows:
        t.add_row(
            r["symbol"],
            _num(r["last_price"]),
            _pct(r["vol_move"]),
            _pct(r["typical_move"]),
            _pct(r["results_move"]),
            _num(r["results_move_rs"]),
            _num(r["ratio"]),
            str(r["events"]),
            _pct(r["up_share"]),
        )
    console.print(t)
    console.print(
        "Results needs 3+ past results notices in the stored news; PSX has no traded options, "
        "so these are measured moves, not implied ones."
    )
    if len(rows) > 1:
        console.print(f"Saved {_report(paths, 'results_moves.csv', pd.DataFrame(rows))}")


@quant_app.command("portfolio")
def portfolio_cmd(
    cap: Annotated[float, typer.Option(help="Most any one stock may hold (0.15 = 15%)")] = 0.15,
    lookback: Annotated[int, typer.Option(help="Sessions used to estimate risk")] = 252,
    rebalance: Annotated[int, typer.Option(help="Sessions between rebalances")] = 21,
    oos_from: Annotated[
        Optional[datetime.datetime],
        typer.Option("--oos-from", formats=["%Y-%m-%d"], help="Start of the later period"),
    ] = None,
) -> None:
    """KMI-30 portfolio builder: today's weights per scheme and a rebalancing backtest."""
    from psx_predictor.quant.data import load_closes
    from psx_predictor.quant.portfolio import (
        METHODS,
        compare_portfolios,
        correlation_network,
        current_weights,
    )

    _, paths, symbols = _setup(None, True)
    closes = load_closes(paths, symbols)
    if len(closes) < 3:
        console.print("[bold red]Need processed prices for at least three stocks.[/bold red]")
        raise typer.Exit(code=1)
    try:
        weights, stats = current_weights(closes, lookback=lookback, cap=cap)
    except ValueError as e:
        console.print(f"[bold red]{e}[/bold red]")
        raise typer.Exit(code=1) from e
    methods = list(METHODS)
    t = _table(
        f"Today's weights (risk from the last {lookback} sessions, cap {cap:.0%})",
        ["Stock", *[METHODS[m] for m in methods]],
    )
    order = weights["min_variance"].sort_values(ascending=False).index
    for sym in order:
        t.add_row(sym, *[f"{weights.loc[sym, m]:.1%}" for m in methods])
    console.print(t)
    t2 = _table(
        "Portfolio risk today",
        [
            "Scheme",
            "Volatility",
            "Diversification",
            "Effective stocks",
            "Largest weight",
            "Largest risk share",
        ],
    )
    for _, r in stats.iterrows():
        t2.add_row(
            r["name"],
            _pct(r["volatility"]),
            _num(r["diversification"]),
            _num(r["effective_stocks"], ".1f"),
            _pct(r["largest_weight"]),
            _pct(r["largest_risk_share"]),
        )
    console.print(t2)
    try:
        net = correlation_network(closes, lookback=lookback)
        hubs = net["nodes"].sort_values(["degree", "avg_corr"], ascending=False).head(5)
        groups = net["nodes"].groupby("cluster").apply(lambda g: ", ".join(sorted(g.index)))
        console.print(
            f"Average correlation between stocks: {net['avg_corr']:.2f}. Most connected: "
            + ", ".join(f"{s} ({int(r['degree'])} links)" for s, r in hubs.iterrows())
        )
        for k, members in groups.items():
            console.print(f"  Group {k}: {members}")
    except ValueError:
        pass
    split = oos_from.date() if oos_from else None
    with console.status("Backtesting every scheme..."):
        try:
            table, _ = compare_portfolios(
                closes, lookback=lookback, rebalance=rebalance, cap=cap, split_date=split
            )
        except ValueError as e:
            console.print(f"[yellow]Backtest skipped: {e}[/yellow]")
            table = pd.DataFrame()
    if not table.empty:
        t3 = _table(
            f"Rebalanced every {rebalance} sessions, after PSX costs",
            [
                "Scheme",
                "Return",
                "A year",
                "Volatility",
                "Return / risk",
                "Max DD",
                "Turnover",
                "Later",
                "Later equal wt",
            ],
        )
        for _, r in table.iterrows():
            t3.add_row(
                r["name"],
                _pct(r["total_return"], True),
                _pct(r["cagr"], True),
                _pct(r["volatility"]),
                _num(r["return_to_risk"]),
                _pct(r["max_drawdown"], True),
                _pct(r["avg_turnover"]),
                _pct(r.get("later_return"), True),
                _pct(r.get("later_bh_return"), True),
            )
        console.print(t3)
        start = table["split_date"].iloc[0]
        console.print(
            f"Later period starts {start}. Weights at each rebalance use only earlier prices."
        )
        console.print(f"Saved {_report(paths, 'portfolio_backtest.csv', table)}")
    out = weights.reset_index().rename(columns={"index": "symbol"})
    console.print(f"Saved {_report(paths, 'portfolio_weights.csv', out)}")
