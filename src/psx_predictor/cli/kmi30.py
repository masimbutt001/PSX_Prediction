"""`psx data kmi30`: past KMI-30 lists and the prices of stocks that left the index."""

from __future__ import annotations

import datetime
import time
from typing import Annotated, Optional

import typer

from psx_predictor.cli.quant import _setup, _table, console

# Pause between two stocks when fetching prices of past members.
PRICE_PAUSE_SECONDS = 3.0


def kmi30_cmd(
    show: Annotated[
        bool, typer.Option("--show", help="Only show the saved lists; download nothing")
    ] = False,
    max_files: Annotated[
        Optional[int], typer.Option(help="Stop after this many PSX files (for a quick try)")
    ] = None,
    prices: Annotated[
        bool, typer.Option(help="Also fetch prices of stocks that left the index")
    ] = True,
) -> None:
    """Load every KMI-30 list since November 2021, so tests can use the right stocks.

    PSX is asked for one small file at a time, 10 seconds apart: about 100 files the
    first time (roughly 20 minutes), then one a week. It is safe to stop and run again.
    """
    from psx_predictor.collectors.kmi30_members import KMI30Members

    cfg, paths, followed = _setup(None, True)
    members = KMI30Members(paths)
    if not show:
        with console.status("Asking PSX for KMI-30 lists...") as status:
            res = members.update(
                max_files=max_files,
                progress=lambda day: status.update(f"Reading the list of {day:%d %b %Y}..."),
            )
        console.print(f"{res.fetched} lists read, {res.no_file} days without a file.")
        for err in res.errors:
            console.print(f"[yellow]{err}[/yellow]")
    lists = members.lists()
    if not lists:
        console.print("[bold red]No KMI-30 lists saved yet.[/bold red]")
        raise typer.Exit(code=1)

    table = _table("Changes to the KMI-30 list", ["First session", "Joined", "Left"])
    for change in members.changes():
        table.add_row(
            f"{change.day}", ", ".join(change.added) or "-", ", ".join(change.removed) or "-"
        )
    console.print(table)
    console.print(
        f"{len(lists)} lists from {min(lists)} to {max(lists)}; "
        f"{len(members.ever_members())} different stocks."
    )
    warning = members.universe_warning(followed)
    if warning:
        console.print(f"[bold yellow]{warning}[/bold yellow]")
    if prices and not show:
        _fetch_past_prices(paths, [s for s in members.ever_members() if s not in set(followed)])


def _fetch_past_prices(paths: dict, symbols: list[str]) -> None:  # type: ignore[type-arg]
    """Prices of past members that are not saved yet, one stock at a time."""
    from psx_predictor.macro.index_collector import HISTORY_START
    from psx_predictor.processing.known_actions import fetch_yahoo_actions, save_actions
    from psx_predictor.processing.pipeline import DataBootstrapPipeline

    wanted = [s for s in symbols if not (paths["processed_prices"] / f"{s}.parquet").exists()]
    if not wanted:
        return
    console.print(f"Fetching prices of {len(wanted)} past members: {', '.join(wanted)}")
    try:
        actions, _ = fetch_yahoo_actions(wanted)
        if not actions.empty:
            save_actions(
                actions, paths["root"], replace_symbols=sorted(set(actions["symbol"]))
            )
    except Exception as e:  # prices are still useful without the recorded dividends
        console.print(f"[yellow]Dividends and bonus issues not loaded: {e}[/yellow]")
    pipeline = DataBootstrapPipeline(storage_paths=paths)
    for i, sym in enumerate(wanted):
        if i:
            time.sleep(PRICE_PAUSE_SECONDS)
        res = pipeline.bootstrap_symbol(
            sym, start_date=HISTORY_START, end_date=datetime.date.today()
        )
        text = (
            f"{res.record_count} sessions, {res.start_date} to {res.end_date}"
            if res.status == "SUCCESS"
            else f"[yellow]no prices ({res.error_message})[/yellow]"
        )
        console.print(f"  {sym}: {text}")
