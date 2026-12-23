"""`psx features ...`: indicators and the combined dataset."""

from typing import Annotated, Optional

import typer
from rich import box
from rich.panel import Panel
from rich.table import Table

from psx_predictor.cli.common import console

features_app = typer.Typer(help="Calculate and manage engineered feature stores")


@features_app.command("build")
def features_build(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated symbols to compute features for (e.g. 'OGDC,PPL'). "
            "If omitted, processes all available datasets in processed storage.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Calculate features without saving to disk"),
    ] = False,
    with_targets: Annotated[
        bool,
        typer.Option(
            "--with-targets/--without-targets",
            help="Append supervised prediction targets (direction, 3-class, return)",
        ),
    ] = True,
) -> None:
    """Compute vectorized technical indicators for processed market datasets."""
    from psx_predictor.features.builder import TechnicalFeatureBuilder

    target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None

    console.print(
        "Starting technical feature generation | "
        f"Targets: {'[green]INCLUDED[/green]' if with_targets else '[dim]EXCLUDED[/dim]'} | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    builder = TechnicalFeatureBuilder()
    universe_result = builder.build_universe(
        symbols=target_syms,
        save=not dry_run,
        with_targets=with_targets,
    )

    # Render summary table
    table = Table(title="Technical Feature Generation Results", box=box.ROUNDED)
    table.add_column("Symbol", style="bold cyan")
    table.add_column("Status", justify="center")
    table.add_column("Sessions", justify="right")
    table.add_column("Features", justify="right")
    table.add_column("Date Span", justify="center")
    table.add_column("Duration", justify="right")

    for sym, res in universe_result.symbol_results.items():
        if res.status == "SUCCESS":
            status_style = "[bold green]SUCCESS[/bold green]"
        else:
            status_style = f"[bold red]FAILED[/bold red] ({res.error_message})"

        span_str = f"{res.start_date} -> {res.end_date}" if res.start_date else "N/A"
        table.add_row(
            sym,
            status_style,
            str(res.total_records),
            str(res.feature_count),
            span_str,
            f"{res.duration_seconds:.2f}s",
        )

    console.print(table)

    summary_panel = Panel(
        f"[bold]Total Symbols:[/bold] {universe_result.total_symbols}  |  "
        f"[bold green]Successful:[/bold green] {universe_result.successful_symbols}  |  "
        f"[bold red]Failed:[/bold red] {universe_result.failed_symbols}\n"
        f"[bold cyan]Total Feature Rows Generated:[/bold cyan] {universe_result.total_records:,}",
        title="Features Summary",
        border_style="cyan",
    )
    console.print(summary_panel)

    if dry_run:
        console.print("[dim yellow]Dry run active: No files saved to disk.[/dim yellow]")
    else:
        manifest_file = builder.storage_paths["features_technical"] / "feature_manifest.json"
        if manifest_file.exists():
            console.print(f"[bold green]Saved feature manifest to:[/bold green] {manifest_file}")


@features_app.command("merge")
def features_merge(
    symbol: Annotated[
        Optional[str],
        typer.Option("--symbol", "-s", help="Single PSX symbol to merge (e.g. 'OGDC')"),
    ] = None,
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            help="Comma-separated symbols to merge (e.g. 'OGDC,PPL,SYS').",
        ),
    ] = None,
    all_symbols: Annotated[
        bool,
        typer.Option("--all", "-a", help="Merge all available symbols in processed storage"),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Compute combined features without saving to disk"),
    ] = False,
) -> None:
    """Merge price technical indicators, news sentiment, and macro series."""
    from psx_predictor.features.merger import MultiModalFeatureMerger

    target_syms: Optional[list[str]] = None
    if symbol:
        target_syms = [symbol.strip().upper()]
    elif symbols:
        target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]

    sym_display = ", ".join(target_syms) if target_syms else "All Available Symbols"
    console.print(
        f"Starting multi-modal feature merge | Target(s): [cyan]{sym_display}[/cyan] | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    merger = MultiModalFeatureMerger()
    summary = merger.merge_universe(symbols=target_syms, save=not dry_run)

    table = Table(title="Multi-Modal Feature Merge Summary", box=box.ROUNDED)
    table.add_column("Symbol", style="bold cyan")
    table.add_column("Status", justify="center")
    table.add_column("Sessions", justify="right")
    table.add_column("Feats (T/N/M/I)", justify="center")
    table.add_column("Date Span", justify="center")

    for sym, res in summary["symbols"].items():
        st = res["status"]
        if st == "SUCCESS":
            status_style = "[bold green]SUCCESS[/bold green]"
        elif st == "SKIPPED":
            status_style = "[yellow]SKIPPED[/yellow]"
        else:
            status_style = f"[bold red]FAILED[/bold red] ({res.get('error_message', '')})"

        feats_breakdown = (
            f"{res['tech_features_count']}/{res['news_features_count']}/"
            f"{res['macro_features_count']}/{res['interaction_features_count']}"
            if st == "SUCCESS"
            else "N/A"
        )
        span_str = (
            f"{res['start_date']} -> {res['end_date']}" if res.get("start_date") else "N/A"
        )

        table.add_row(
            sym,
            status_style,
            str(res["total_records"]),
            feats_breakdown,
            span_str,
        )

    console.print(table)

    summary_panel = Panel(
        f"[bold]Total Symbols:[/bold] {summary['total_requested']}  |  "
        f"[bold green]Successful:[/bold green] {summary['successful']}  |  "
        f"[bold red]Failed:[/bold red] {summary['failed']}\n"
        f"[bold cyan]Total Combined Records:[/bold cyan] {summary['total_records']:,}",
        title="Multi-Modal Merge Overview",
        border_style="cyan",
    )
    console.print(summary_panel)
