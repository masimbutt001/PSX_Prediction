"""`psx backtest`: trading rules on past prices."""

import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

import pandas as pd
import typer
from rich import box
from rich.table import Table

from psx_predictor.cli.common import console
from psx_predictor.config.loader import load_config
from psx_predictor.storage.parquet_io import read_parquet
from psx_predictor.storage.paths import get_storage_paths


def backtest_command(
    symbol: Annotated[
        Optional[str],
        typer.Option("--symbol", "-s", help="PSX ticker symbol to backtest (e.g. OGDC)"),
    ] = None,
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            help=(
                "Trading strategy: 'compare' (every library strategy plus swing, all "
                "stocks), 'swing', a library strategy (ma_crossover, macd, ao_saucer, "
                "heikin_ashi, psar, bb_w_bottom, rsi_pattern, candle_reversal, "
                "dual_thrust, momentum_1d), or the model-based 'sma_crossover', "
                "'naive_persistence', 'logistic'"
            ),
        ),
    ] = "sma_crossover",
    all_symbols: Annotated[
        bool,
        typer.Option(
            "--all", help="Swing and library strategies: backtest every stock in the universe"
        ),
    ] = False,
    initial_cash: Annotated[
        float,
        typer.Option(
            "--initial-cash",
            help="Starting cash portfolio allocation in PKR (default: 1,000,000)",
        ),
    ] = 1_000_000.0,
    rf_rate: Annotated[
        float,
        typer.Option(
            "--rf-rate",
            help="Annual risk-free benchmark rate (default: 0.15 for 15% SBP policy rate)",
        ),
    ] = 0.15,
    hold_band: Annotated[
        float,
        typer.Option(
            "--hold-band",
            help="Logistic only: trade only when P(up) is outside 0.5 +/- band (default 0.05)",
        ),
    ] = 0.05,
    oos_from: Annotated[
        Optional[str],
        typer.Option(
            "--oos-from",
            help="Swing only: first date of the later (out-of-sample) period, YYYY-MM-DD "
            "(default: the last 30% of each stock's sessions)",
        ),
    ] = None,
) -> None:
    """Simulate trading strategy with realistic PSX transaction frictions and circuit locks."""
    from psx_predictor.backtesting.metrics import display_backtest_report
    from psx_predictor.backtesting.runner import BacktestRunner
    from psx_predictor.backtesting.strategies import STRATEGIES

    strat_key = strategy.strip().lower()
    split = None
    if oos_from:
        try:
            split = datetime.date.fromisoformat(oos_from)
        except ValueError as exc:
            console.print("[bold red]--oos-from must be a date like 2025-06-01.[/bold red]")
            raise typer.Exit(code=1) from exc
    if strat_key == "swing":
        _swing_backtest_cli(symbol, all_symbols, initial_cash, rf_rate, split)
        return
    if strat_key == "compare" or strat_key in STRATEGIES:
        _library_backtest_cli(strat_key, symbol, all_symbols, initial_cash, rf_rate, split)
        return
    if not symbol:
        console.print("[bold red]--symbol is required for this strategy.[/bold red]")
        raise typer.Exit(code=1)

    clean_sym = symbol.strip().upper()
    console.print(
        f"Initiating backtest for [bold cyan]{clean_sym}[/bold cyan] | "
        f"Strategy: [yellow]{strategy}[/yellow] | Capital: [green]PKR {initial_cash:,.0f}[/green]"
    )

    runner = BacktestRunner()
    try:
        sim_result, metrics = runner.run_strategy(
            symbol=clean_sym,
            strategy=strategy,
            initial_cash=initial_cash,
            risk_free_rate=rf_rate,
            hold_band=hold_band,
        )
    except FileNotFoundError as fnf:
        console.print(f"[bold red]Data Error:[/bold red] {fnf}")
        raise typer.Exit(code=1) from fnf
    except Exception as exc:
        console.print(f"[bold red]Backtest Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    display_backtest_report(metrics=metrics, result=sim_result, console=console)
    bench = runner.buy_and_hold_return(clean_sym, sim_result)
    if bench is not None:
        verdict = "beats" if sim_result.total_return > bench else "does not beat"
        console.print(
            f"Buy-and-hold over the same sessions: [bold]{bench:+.1%}[/bold] "
            f"(strategy {sim_result.total_return:+.1%}, {verdict} buy-and-hold)"
        )


def _swing_backtest_cli(
    symbol: Optional[str],
    all_symbols: bool,
    initial_cash: float,
    rf_rate: float,
    oos_from: Optional[datetime.date] = None,
) -> None:
    """Backtest the swing pullback strategy on processed prices and print a summary."""
    from psx_predictor.backtesting.swing import (
        blackout_windows_from_news,
        market_uptrend,
        run_swing_backtest,
    )
    from psx_predictor.backtesting.universe import TestUniverse, load_test_universe

    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    if all_symbols:
        symbols = [s.symbol for s in cfg.stocks]
    elif symbol:
        symbols = [symbol.strip().upper()]
    else:
        console.print("[bold red]Pass --symbol SYMBOL or --all.[/bold red]")
        raise typer.Exit(code=1)

    def _read(path: Path) -> pd.DataFrame:
        try:
            return read_parquet(path) if path.exists() else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    news = _read(paths["processed_news"] / "news_signals.parquet")
    market = market_uptrend(_read(paths["processed_macro"] / "macro_daily.parquet"))
    table = Table(
        title="Swing pullback strategy vs buy and hold (after PSX costs)", box=box.ROUNDED
    )
    for col in (
        "Stock",
        "From",
        "Trades",
        "Win rate",
        "Avg R",
        "Return",
        "Max DD",
        "B&H return",
        "B&H max DD",
        "In market",
        "Later from",
        "Later return",
        "Later B&H",
    ):
        table.add_column(col, justify="left" if col in ("Stock", "From", "Later from") else "right")
    notes: set[str] = set()
    later: list[tuple[float, float]] = []
    if symbol:
        universe = TestUniverse(
            {s: _read(paths["processed_prices"] / f"{s}.parquet") for s in symbols}
        )
    else:
        universe = load_test_universe(
            paths, symbols, lambda s: _read(paths["processed_prices"] / f"{s}.parquet")
        )
        notes.add(universe.note)
    for sym, prices in universe.prices.items():
        if prices.empty or "trade_date" not in prices.columns:
            console.print(f"[yellow]{sym}: no processed prices, skipped.[/yellow]")
            continue
        try:
            res = run_swing_backtest(
                prices,
                sym,
                initial_cash=initial_cash,
                blackout_windows=blackout_windows_from_news(news, sym),
                market_filter=market,
                risk_free_rate=rf_rate,
                in_index=universe.membership.get(sym),
            )
        except ValueError as exc:
            console.print(f"[yellow]{sym}: {exc}[/yellow]")
            continue
        s = res.summary()
        p = res.periods(oos_from)
        if p:
            later.append((p["later_return"], p["later_bh_return"]))
        table.add_row(
            sym,
            str(res.simulation.equity_curve["trade_date"].iloc[0]),
            str(s["trades"]),
            f"{s['win_rate']:.0%}",
            f"{s['avg_r']:+.2f}",
            f"{s['total_return']:+.1%}",
            f"{s['max_drawdown']:.1%}",
            f"{s['bh_return']:+.1%}",
            f"{s['bh_max_drawdown']:.1%}",
            f"{s['exposure']:.0%}",
            str(p.get("split_date", "-")),
            f"{p['later_return']:+.1%}" if p else "-",
            f"{p['later_bh_return']:+.1%}" if p else "-",
        )
        for n in res.notes:
            notes.add(f"{sym}: {n}" if "adjusted" in n or "still open" in n else n)
    console.print(table)
    if later:
        wins = sum(1 for strat, bh in later if strat > bh)
        avg_s = sum(x for x, _ in later) / len(later)
        avg_b = sum(y for _, y in later) / len(later)
        console.print(
            f"Later period (out of sample): the strategy beat buy-and-hold on "
            f"[bold]{wins} of {len(later)}[/bold] stocks; average return "
            f"[bold]{avg_s:+.1%}[/bold] vs buy-and-hold [bold]{avg_b:+.1%}[/bold]."
        )
    for n in sorted(notes):
        console.print(f"[dim]- {n}[/dim]")


def _library_backtest_cli(
    strat_key: str,
    symbol: Optional[str],
    all_symbols: bool,
    initial_cash: float,
    rf_rate: float,
    oos_from: Optional[datetime.date] = None,
) -> None:
    """Backtest one library strategy, or compare all of them, on processed prices."""
    from psx_predictor.backtesting.strategies import (
        STRATEGIES,
        compare_strategies,
        summarize_comparison,
    )
    from psx_predictor.backtesting.swing import blackout_windows_from_news, market_uptrend
    from psx_predictor.backtesting.universe import load_test_universe

    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    compare = strat_key == "compare"
    if all_symbols or (compare and not symbol):
        symbols = [s.symbol for s in cfg.stocks]
    elif symbol:
        symbols = [symbol.strip().upper()]
    else:
        console.print("[bold red]Pass --symbol SYMBOL or --all.[/bold red]")
        raise typer.Exit(code=1)

    def _read(path: Path) -> pd.DataFrame:
        try:
            return read_parquet(path) if path.exists() else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    def _prices(sym: str) -> pd.DataFrame:
        return _read(paths["processed_prices"] / f"{sym}.parquet")

    membership = None
    if symbol:
        prices = {s: _prices(s) for s in symbols}
        missing = sorted(s for s, df in prices.items() if df.empty)
        if missing:
            console.print(f"[yellow]No processed prices for {', '.join(missing)}.[/yellow]")
    else:
        universe = load_test_universe(paths, symbols, _prices)
        prices, membership = universe.prices, universe.membership
        console.print(f"[dim]{universe.note}[/dim]")
    news = _read(paths["processed_news"] / "news_signals.parquet")
    market = market_uptrend(_read(paths["processed_macro"] / "macro_daily.parquet"))

    def swing_inputs(sym: str) -> dict[str, Any]:
        return {"blackout_windows": blackout_windows_from_news(news, sym), "market_filter": market}

    keys = list(STRATEGIES) if compare else [strat_key]
    with console.status(f"Backtesting {len(keys)} strateg{'ies' if len(keys) > 1 else 'y'}..."):
        rows = compare_strategies(
            {s: df for s, df in prices.items() if not df.empty},
            strategies=keys,
            initial_cash=initial_cash,
            risk_free_rate=rf_rate,
            split_date=oos_from,
            include_swing=compare,
            swing_inputs=swing_inputs,
            membership=membership,
        )
    if rows.empty:
        console.print("[bold red]No stock has enough price history (200+ sessions).[/bold red]")
        raise typer.Exit(code=1)

    def pct(v: Any) -> str:
        return "-" if v is None or pd.isna(v) else f"{v:+.1%}"

    if compare:
        summary = summarize_comparison(rows)
        table = Table(
            title="All strategies vs buy and hold (after PSX costs, average per stock)",
            box=box.ROUNDED,
        )
        for col in (
            "Strategy",
            "Stocks",
            "Trades",
            "Win rate",
            "Return",
            "Max DD",
            "In market",
            "B&H",
            "Later return",
            "Later B&H",
            "Later vs B&H",
            "Beat B&H later",
        ):
            table.add_column(col, justify="left" if col == "Strategy" else "right")
        for _, r in summary.iterrows():
            table.add_row(
                str(r["strategy"]),
                str(int(r["stocks"])),
                f"{r['trades']:.1f}",
                f"{r['win_rate']:.0%}",
                pct(r["total_return"]),
                f"{r['max_drawdown']:.1%}",
                f"{r['exposure']:.0%}",
                pct(r["bh_return"]),
                pct(r["later_return"]),
                pct(r["later_bh_return"]),
                pct(r["later_excess"]),
                f"{int(r['later_beats_bh'])} of {int(r['later_stocks'])}",
            )
        console.print(table)
        console.print(
            "[dim]Later = the last 30% of each stock's sessions (or from --oos-from): the "
            "fairest test, since the rules were not tuned on it. With this many strategies, "
            "expect one or two to look good by luck.[/dim]"
        )
    else:
        strat = STRATEGIES[strat_key]
        table = Table(title=f"{strat.name} vs buy and hold (after PSX costs)", box=box.ROUNDED)
        for col in (
            "Stock",
            "Trades",
            "Win rate",
            "Return",
            "Max DD",
            "In market",
            "B&H",
            "Later from",
            "Later return",
            "Later B&H",
        ):
            table.add_column(col, justify="left" if col in ("Stock", "Later from") else "right")
        for _, r in rows.iterrows():
            table.add_row(
                str(r["symbol"]),
                str(int(r["trades"])),
                f"{r['win_rate']:.0%}",
                pct(r["total_return"]),
                f"{r['max_drawdown']:.1%}",
                f"{r['exposure']:.0%}",
                pct(r["bh_return"]),
                str(r["split_date"] or "-"),
                pct(r["later_return"]),
                pct(r["later_bh_return"]),
            )
        console.print(table)
        console.print(f"[dim]{strat.description}[/dim]")

    reports = Path(cfg.settings.data_dir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / ("strategy_comparison.csv" if compare else f"strategy_{strat_key}.csv")
    rows.to_csv(out, index=False)
    console.print(f"[dim]Per-stock results saved to {out}[/dim]")
