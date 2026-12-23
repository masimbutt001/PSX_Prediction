"""`psx smartmoney ...`: accumulation and distribution footprints per stock."""

from __future__ import annotations

import datetime
from typing import Annotated, Optional

import pandas as pd
import typer

from psx_predictor.cli.quant import _num, _pct, _report, _setup, _table, console

smart_money_app = typer.Typer(
    help="Smart money footprints: accumulation and distribution from price and volume",
    no_args_is_help=True,
)


@smart_money_app.command("scan")
def scan_cmd(
    symbol: Annotated[
        Optional[str], typer.Option("--symbol", "-s", help="Stock(s), comma separated")
    ] = None,
    all_symbols: Annotated[bool, typer.Option("--all", help="Every stock in the universe")] = False,
    reasons: Annotated[
        bool, typer.Option("--reasons", help="Print every reason behind each score")
    ] = False,
) -> None:
    """Latest accumulation/distribution score per stock (saved to smart_money_scan.csv)."""
    from psx_predictor.quant.smart_money import latest_reading, load_prices, smart_money_frame

    _, paths, symbols = _setup(symbol, all_symbols or not symbol)
    prices = load_prices(paths, symbols)
    if not prices:
        console.print("[bold red]No processed prices found.[/bold red]")
        raise typer.Exit(code=1)
    readings = []
    for sym, df in prices.items():
        r = latest_reading(sym, smart_money_frame(df))
        if r is not None:
            readings.append(r)
    if not readings:
        console.print("[bold red]Not enough price history (40+ sessions) for any stock.[/bold red]")
        raise typer.Exit(code=1)
    readings.sort(key=lambda r: -r.score)
    t = _table(
        f"Smart money score, latest session ({readings[0].date})",
        [
            "Stock",
            "Score",
            "Reading",
            "5d change",
            "Money flow",
            "Volume flow",
            "Vol x avg",
            "Spikes up/down",
            "Divergence",
        ],
    )
    for r in readings:
        row = r.to_row()
        t.add_row(
            r.symbol,
            f"{r.score:+.0f}",
            r.label,
            "-" if row["score_change_5d"] is None else f"{row['score_change_5d']:+.0f}",
            _num(r.cmf),
            _num(r.volume_flow),
            _num(r.rel_volume, ".1f"),
            f"{r.spikes_up}/{r.spikes_down}",
            r.divergence or "-",
        )
    console.print(t)
    if reasons:
        for r in readings:
            console.print(f"[bold]{r.symbol}[/bold] {r.label} ({r.score:+.0f})")
            for line in r.reasons:
                console.print(f"  - {line}")
    console.print(
        "Score -100 (distribution) to +100 (accumulation) from money flow, volume on up vs "
        "down days, heavy-volume days and price-volume divergence over the last 10-20 "
        "sessions. It shows footprints, not who traded. Check `psx smartmoney backtest`."
    )
    frame = pd.DataFrame([r.to_row() for r in readings])
    console.print(f"Saved {_report(paths, 'smart_money_scan.csv', frame)}")


@smart_money_app.command("backtest")
def backtest_cmd(
    symbol: Annotated[
        Optional[str], typer.Option("--symbol", "-s", help="Stock(s), comma separated")
    ] = None,
    all_symbols: Annotated[bool, typer.Option("--all", help="Every stock in the universe")] = False,
    oos_from: Annotated[
        Optional[datetime.datetime],
        typer.Option("--oos-from", formats=["%Y-%m-%d"], help="Start of the later period"),
    ] = None,
) -> None:
    """Did a high score lead to better 5/10/20-session returns than usual?"""
    from psx_predictor.quant.smart_money import load_prices, score_backtest, smart_money_frame

    _, paths, symbols = _setup(symbol, all_symbols or not symbol)
    membership = None
    if symbol:
        prices = load_prices(paths, symbols)
    else:
        from psx_predictor.backtesting.universe import load_test_universe

        universe = load_test_universe(
            paths, symbols, lambda s: load_prices(paths, [s]).get(s, pd.DataFrame())
        )
        prices, membership = universe.prices, universe.membership
        console.print(f"[dim]{universe.note}[/dim]")
    frames = {s: smart_money_frame(df) for s, df in prices.items()}
    frames = {s: f for s, f in frames.items() if not f.empty}
    if not frames:
        console.print("[bold red]Not enough price history for any stock.[/bold red]")
        raise typer.Exit(code=1)
    with console.status(f"Testing the score on {len(frames)} stock(s)..."):
        res = score_backtest(
            frames, split_date=oos_from.date() if oos_from else None, membership=membership
        )
    buckets, auc = res["buckets"], res["auc"]
    if buckets.empty:
        console.print("[bold red]Not enough history after the score starts.[/bold red]")
        raise typer.Exit(code=1)
    split = auc["split_date"].iloc[0] if not auc.empty else None
    for period in [p for p in ("Early", "Later", "All") if p in set(buckets["period"])]:
        sub = buckets[(buckets["period"] == period) & (buckets["horizon"] == 10)]
        title = f"{period} period, next 10 sessions"
        if split is not None and period != "All":
            title += f" ({'before' if period == 'Early' else 'from'} {split})"
        t = _table(title, ["Reading", "Sessions", "Stocks", "Avg return", "vs usual", "Rose"])
        for _, r in sub.iterrows():
            t.add_row(
                r["label"],
                f"{int(r['sessions']):,}",
                str(int(r["stocks"])),
                _pct(r["avg_return"], signed=True),
                _pct(r["excess_vs_usual"], signed=True),
                _pct(r["hit_rate"]),
            )
        console.print(t)
    t = _table(
        "Does the score rank later returns? (AUC, 0.50 = no signal)",
        ["Period", "Horizon", "Sessions", "AUC", "Usual rise rate"],
    )
    for _, r in auc.iterrows():
        t.add_row(
            str(r["period"]),
            f"{int(r['horizon'])} sessions",
            f"{int(r['sessions']):,}",
            _num(r["auc"], ".3f"),
            _pct(r["usual_hit_rate"]),
        )
    console.print(t)
    console.print(
        "'vs usual' compares each stock with its own average return over the same horizon "
        "(buy-and-hold). Forward windows overlap, so gaps under about 0.5% are noise. "
        "Trust only what holds in the later period."
    )
    console.print(f"Saved {_report(paths, 'smart_money_backtest.csv', buckets)}")
    console.print(f"Saved {_report(paths, 'smart_money_auc.csv', auc)}")
