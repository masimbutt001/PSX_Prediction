"""`psx model shared-test` and `psx model shared-train`: one model for all KMI-30 stocks."""

from __future__ import annotations

import datetime
from typing import Annotated, Optional

import pandas as pd
import typer

from psx_predictor.cli.quant import _pct, _report, _setup, _table, console


def _num(value: Optional[float], digits: int = 3) -> str:
    return "-" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def shared_test_cmd(
    start: Annotated[
        Optional[datetime.datetime],
        typer.Option(formats=["%Y-%m-%d"], help="First day of the test (default 2025-01-01)"),
    ] = None,
    end: Annotated[
        Optional[datetime.datetime],
        typer.Option(formats=["%Y-%m-%d"], help="Day after the last one (default today)"),
    ] = None,
    per_stock: Annotated[
        bool, typer.Option(help="Also test one model per stock, for comparison")
    ] = True,
) -> None:
    """Test the shared models quarter by quarter, with past KMI-30 members and costs."""
    from psx_predictor.models import shared
    from psx_predictor.models import shared_evaluation as ev

    _, paths, followed = _setup(None, True)
    first, last = ev.default_period()
    begin = start.date() if start else first
    stop = end.date() if end else last
    built = shared.prepare_features(paths, followed)
    if built:
        console.print(f"Features built for {', '.join(built)}.")
    panel = shared.load_panel(paths, followed)
    if panel.empty:
        console.print("[bold red]No feature files found.[/bold red] Run 'psx features build'.")
        raise typer.Exit(code=1)
    member = panel[panel["in_index"].astype(bool)]
    console.print(
        f"{member['symbol'].nunique()} stocks, {len(member):,} stock-days in the index, "
        f"{member['trade_date'].min():%d %b %Y} to {member['trade_date'].max():%d %b %Y}."
    )
    with console.status("Testing...") as status:
        forecasts = ev.walk_forward(
            panel,
            begin,
            stop,
            paths if per_stock else None,
            progress=lambda quarter: status.update(f"Testing from {quarter}..."),
        )
    if forecasts.empty:
        console.print("[bold red]No sessions in this period.[/bold red]")
        raise typer.Exit(code=1)

    # Compare the methods on the same stock-days.
    same = forecasts.dropna(subset=["per_stock"]) if per_stock else forecasts
    scores = [ev.score_next_day(same, "next_day", "Shared model")]
    if per_stock:
        scores.append(ev.score_next_day(same, "per_stock", "One model per stock"))
    table = _table(
        f"Next session, {begin} to {stop}",
        ["Method", "Forecasts", "AUC", "Brier", "Average chance", "Calls", "Right", "Rule", "t"],
    )
    for s in scores:
        table.add_row(
            s.name,
            f"{s.forecasts:,}",
            _num(s.auc),
            _num(s.brier, 4),
            _num(s.base_brier, 4),
            f"{s.calls:,} ({s.call_share:.0%})",
            _pct(s.hit_rate),
            f"{s.rule} {_pct(s.rule_rate)}",
            _num(s.edge_t, 1),
        )
    console.print(table)

    bar = ev.STRONG_FROM
    tens = [
        ev.score_ten_day(forecasts, "Best 5 each day"),
        ev.score_ten_day(forecasts, f"Best 5, {bar:.0%} or more", strong_from=bar),
    ]
    table = _table(
        "Ten sessions, against holding every KMI-30 stock",
        ["Picks", "Days", "Order skill (t)", "Lead (t)", "After costs", "Beat middle", "By year"],
    )
    for d in tens:
        table.add_row(
            d.name,
            str(d.days),
            f"{d.order_skill:+.3f} ({_num(d.order_t, 1)})",
            f"{_pct(d.lead, signed=True)} ({_num(d.lead_t, 1)})",
            _pct(d.lead_after_costs, signed=True),
            _pct(d.beat_middle),
            ", ".join(f"{y}: {_pct(v, signed=True)}" for y, v in d.by_year.items()),
        )
    console.print(table)
    _report(paths, "shared_model_next_day.csv", pd.DataFrame([s.to_dict() for s in scores]))
    _report(paths, "shared_model_ten_day.csv", pd.DataFrame([d.to_dict() for d in tens]))


def shared_train_cmd() -> None:
    """Train the shared models on all history and save them under data/models."""
    from psx_predictor.models import shared

    _, paths, followed = _setup(None, True)
    shared.prepare_features(paths, followed)
    try:
        models = shared.train(shared.load_panel(paths, followed))
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    path = models.save(paths)
    info = models.info
    console.print(
        f"Trained on {info.stock_days:,} stock-days of {info.stocks} stocks up to "
        f"{info.data_to}. Saved to {path}."
    )
