"""`psx flows ...`: futures positioning and insider filings (who is trading)."""

from __future__ import annotations

import datetime
from typing import Annotated, Any, Optional

import pandas as pd
import typer

from psx_predictor.cli.quant import _num, _pct, _report, _setup, _table, console

flows_app = typer.Typer(
    help="Who is trading: futures positioning from PSX daily files and insider filings",
    no_args_is_help=True,
)

DateOpt = Annotated[
    Optional[datetime.datetime], typer.Option(formats=["%Y-%m-%d"], help="YYYY-MM-DD")
]


def _frames(paths: dict[str, Any], symbols: list[str]) -> dict[str, pd.DataFrame]:
    from psx_predictor.flows.futures import FuturesStore, positioning

    rows = FuturesStore(paths).load_rows()
    if rows.empty:
        return {}
    frames = {s: positioning(rows, s) for s in symbols}
    return {s: f for s, f in frames.items() if not f.empty}


@flows_app.command("update")
def update_cmd(
    since: DateOpt = None,
    until: DateOpt = None,
    max_days: Annotated[
        Optional[int], typer.Option(help="Stop after this many downloads (for a quick try)")
    ] = None,
) -> None:
    """Download PSX daily market summary files and keep the futures rows.

    The first run backfills from 2022-09-01, newest first (about 1,000 files). Files
    are fetched one at a time with a 2 second pause and longer waits after errors, so
    PSX is not loaded. Progress is saved every 20 sessions, so it is safe to stop and
    run again; later runs fetch only the sessions not stored yet.
    """
    from psx_predictor.flows.futures import FuturesStore

    cfg, paths, symbols = _setup(None, True)
    store = FuturesStore(paths)
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeRemainingColumn

    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as bar:
        task = bar.add_task("Downloading PSX daily files", total=None)

        def _tick(done: int, total: int, day: datetime.date) -> None:
            bar.update(task, completed=done, total=total, description=f"Fetching {day}")

        res = store.update(
            since=since.date() if since else None,
            until=until.date() if until else None,
            underlyings=symbols,
            max_days=max_days,
            progress=_tick,
        )
    console.print(
        f"Checked {res['requested']} session(s) {res['first'] or ''} to {res['last'] or ''}: "
        f"{res['stored']} stored, {res['no_file']} without a file (holidays)."
    )
    for err in res["errors"][:5]:
        console.print(f"[yellow]{err}[/yellow]")
    rows = store.load_rows()
    if not rows.empty:
        with_fut = rows[rows["contract"].notna()]["underlying"].nunique()
        console.print(
            f"Futures rows on file: {len(rows):,} for {with_fut} stock(s), "
            f"{rows['date'].min()} to {rows['date'].max()}."
        )
    if res["errors"] and not res["stored"]:
        raise typer.Exit(code=1)


@flows_app.command("futures")
def futures_cmd(
    symbol: Annotated[
        Optional[str], typer.Option("--symbol", "-s", help="Stock(s), comma separated")
    ] = None,
) -> None:
    """Latest futures positioning per stock (saved to futures_positioning.csv)."""
    from psx_predictor.flows.futures import latest_positioning

    _, paths, symbols = _setup(symbol, not symbol)
    frames = _frames(paths, symbols)
    if not frames:
        console.print("[bold red]No futures data yet. Run `psx flows update` first.[/bold red]")
        raise typer.Exit(code=1)
    rows = [{"symbol": s, **latest_positioning(f)} for s, f in frames.items()]
    rows.sort(key=lambda r: -(r.get("basis_z") or 0))
    t = _table(
        f"Futures positioning, latest session ({rows[0]['date']})",
        [
            "Stock",
            "Contract",
            "Futures vol",
            "Futures share",
            "vs usual",
            "Basis",
            "Basis z",
            "Reading",
            "Lev. buy/sell 10d",
        ],
    )
    for r in rows:
        t.add_row(
            r["symbol"],
            str(r["front_contract"] or "-"),
            f"{r['fut_volume']:,.0f}",
            _pct(r["fut_share"]),
            _num(r["fut_share_rel"], ".1f") + "x" if r["fut_share_rel"] is not None else "-",
            _pct(r["basis"], signed=True),
            _num(r["basis_z"], "+.1f"),
            r["reading"] or "-",
            f"{r['leveraged_buying_10d']}/{r['leveraged_selling_10d']}",
        )
    console.print(t)
    console.print(
        "Futures share: futures volume over futures plus ready volume. Basis: most active "
        "deliverable contract over the ready close. 'Leveraged buying' = futures share 1.5x "
        "usual with the basis 1 sd above its 20-session norm on an up day. PSX publishes no "
        "open interest."
    )
    console.print(f"Saved {_report(paths, 'futures_positioning.csv', pd.DataFrame(rows))}")


@flows_app.command("insiders")
def insiders_cmd(
    symbol: Annotated[Optional[str], typer.Option("--symbol", "-s", help="One stock")] = None,
    days: Annotated[int, typer.Option(help="Look back this many days")] = 180,
) -> None:
    """Insider filings (director/CEO/executive/substantial shareholder) and buy-backs."""
    from psx_predictor.flows.insiders import insider_events, load_announcements

    _, paths, symbols = _setup(None, True)
    ev = insider_events(load_announcements(paths), symbol)
    if not symbol:
        ev = ev[ev["symbol"].isin(symbols)]
    cut = datetime.date.today() - datetime.timedelta(days=days)
    ev = ev[ev["date"] >= cut]
    if ev.empty:
        console.print(f"No insider filings or buy-backs in the stored announcements since {cut}.")
        raise typer.Exit()
    t = _table(f"Insider filings and buy-backs since {cut}", ["Date", "Stock", "Kind", "Title"])
    for _, r in ev.iterrows():
        t.add_row(str(r["date"]), r["symbol"], r["kind"], str(r["title"])[:90])
    console.print(t)
    console.print(
        "PSX files these as scanned forms, so direction and size are in the document link "
        "(see the CSV), not read by the app yet. Announcements are stored from when the "
        "daily run started collecting them."
    )
    console.print(f"Saved {_report(paths, 'insider_filings.csv', ev)}")


@flows_app.command("backtest")
def backtest_cmd(
    oos_from: Annotated[
        Optional[datetime.datetime],
        typer.Option("--oos-from", formats=["%Y-%m-%d"], help="Start of the later period"),
    ] = None,
) -> None:
    """Did futures readings come before better or worse returns than usual?"""
    from psx_predictor.flows.futures import signal_test

    _, paths, symbols = _setup(None, True)
    frames = _frames(paths, symbols)
    if not frames:
        console.print("[bold red]No futures data yet. Run `psx flows update` first.[/bold red]")
        raise typer.Exit(code=1)
    res = signal_test(frames, split_date=oos_from.date() if oos_from else None)
    if res.empty:
        console.print("[bold red]Not enough futures history to test.[/bold red]")
        raise typer.Exit(code=1)
    split = res["split_date"].iloc[0]
    for period in [p for p in ("Early", "Later", "All") if p in set(res["period"])]:
        sub = res[(res["period"] == period) & (res["horizon"] == 10)]
        title = f"{period} period, next 10 sessions"
        if split is not None and period != "All":
            title += f" ({'before' if period == 'Early' else 'from'} {split})"
        t = _table(title, ["Reading", "Sessions", "Stocks", "Avg return", "vs usual", "Rose / AUC"])
        for _, r in sub.iterrows():
            is_auc = r["reading"] == "AUC basis_z"
            t.add_row(
                r["reading"],
                f"{int(r['sessions']):,}",
                str(int(r["stocks"])),
                "-" if is_auc else _pct(r["avg_return"], signed=True),
                "-" if is_auc else _pct(r["excess_vs_usual"], signed=True),
                _num(r["auc"], ".3f") if is_auc else _pct(r["hit_rate"]),
            )
        console.print(t)
    console.print(
        "'vs usual' compares each stock with its own average forward return. AUC 0.50 means "
        "the basis says nothing about a rise. Trust only what holds in the later period."
    )
    console.print(f"Saved {_report(paths, 'futures_signal_test.csv', res)}")


@flows_app.command("model-test")
def model_test_cmd(
    since: Annotated[
        datetime.datetime,
        typer.Option(formats=["%Y-%m-%d"], help="First test session (walk-forward from here)"),
    ] = datetime.datetime(2024, 1, 1),
    step: Annotated[int, typer.Option(help="Refit the model every this many sessions")] = 20,
    symbol: Annotated[
        Optional[str], typer.Option("--symbol", "-s", help="Stock(s), comma separated")
    ] = None,
    oos_from: Annotated[
        Optional[datetime.datetime],
        typer.Option("--oos-from", formats=["%Y-%m-%d"], help="Start of the later period"),
    ] = None,
) -> None:
    """Would smart money and futures features make the next-day model better?

    Walk-forward test of the live model (XGBoost on the technical features) with and
    without the flow features, on the same sessions. Nothing in the live model changes.
    """
    from psx_predictor.backtesting.periods import default_split_date
    from psx_predictor.flows.futures import FuturesStore, positioning
    from psx_predictor.flows.model_test import (
        flow_features,
        summarise,
        walk_forward,
        with_flow_features,
    )
    from psx_predictor.models.split import DEFAULT_TECHNICAL_FEATURES
    from psx_predictor.quant.smart_money import load_prices
    from psx_predictor.storage.parquet_io import read_parquet

    _, paths, symbols = _setup(symbol, symbol is None)
    prices = load_prices(paths, symbols)
    fut_rows = FuturesStore(paths).load_rows()
    start = pd.Timestamp(since)
    parts = []
    for i, sym in enumerate(symbols, 1):
        feat_path = paths["features_technical"] / f"{sym}_tech_features.parquet"
        if not feat_path.exists() or sym not in prices:
            console.print(f"[yellow]{sym}: no technical features or prices, skipped[/yellow]")
            continue
        tech = read_parquet(feat_path).reset_index(drop=True)
        cols = [
            c
            for c in DEFAULT_TECHNICAL_FEATURES
            if c in tech.columns and tech[c].notna().sum() >= 20
        ]
        fut = positioning(fut_rows, sym) if not fut_rows.empty else None
        df = with_flow_features(tech, flow_features(prices[sym], fut))
        preds = walk_forward(df, cols, start, step=step)
        if preds.empty:
            console.print(f"[yellow]{sym}: not enough sessions after {start.date()}[/yellow]")
            continue
        preds["symbol"] = sym
        parts.append(preds)
        console.print(f"[dim]{i}/{len(symbols)} {sym}: {preds['date'].nunique()} sessions[/dim]")
    if not parts:
        console.print("[bold red]Nothing to test.[/bold red]")
        raise typer.Exit(code=1)
    preds = pd.concat(parts, ignore_index=True)
    split = pd.Timestamp(oos_from) if oos_from else None
    if split is None:
        d = default_split_date(preds["date"])
        split = pd.Timestamp(d) if d is not None else None
    res = summarise(preds, split)
    for period in [p for p in ("Early", "Later", "All") if p in set(res["period"])]:
        sub = res[res["period"] == period]
        title = f"{period} period, next-day direction"
        if split is not None and period != "All":
            title += f" ({'before' if period == 'Early' else 'from'} {split.date()})"
        t = _table(
            title,
            [
                "Features",
                "Sessions",
                "Hit rate",
                "Brier",
                "AUC",
                "BUY signals",
                "BUY right",
                "SELL signals",
                "SELL right",
                "Stocks better",
            ],
        )
        for _, r in sub.iterrows():
            t.add_row(
                r["variant"],
                f"{r['sessions']:,}",
                _pct(r["hit_rate"]),
                _num(r["brier"], ".4f"),
                _num(r["auc"], ".3f"),
                f"{r['buy_signals']:,}",
                _pct(r["buy_hit"]),
                f"{r['sell_signals']:,}",
                _pct(r["sell_hit"]),
                r["stocks_better_brier"],
            )
        console.print(t)
    console.print(
        "Walk-forward: refit every "
        f"{step} sessions on all earlier sessions, scored on sessions it never saw. "
        "Brier: lower is better, 0.250 is a coin flip. 'Stocks better' counts stocks whose "
        "Brier score beat Price only. Trust only what holds in the later period."
    )
    console.print(f"Saved {_report(paths, 'flows_model_test.csv', res)}")
    console.print(f"Saved {_report(paths, 'flows_model_test_predictions.csv', preds)}")
