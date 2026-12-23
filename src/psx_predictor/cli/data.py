"""`psx data ...`: prices, corporate actions and KMI-30 lists."""

import datetime
import json
from pathlib import Path
from typing import Annotated, Optional

import pandas as pd
import typer
from rich import box
from rich.panel import Panel
from rich.table import Table

from psx_predictor.cli.common import console
from psx_predictor.cli.kmi30 import kmi30_cmd
from psx_predictor.config.loader import load_config
from psx_predictor.storage.parquet_io import read_parquet
from psx_predictor.storage.paths import get_storage_paths
from psx_predictor.storage.schemas import PriceDatasetValidator

data_app = typer.Typer(help="Inspect, validate, and query market datasets")


@data_app.command("inspect")
def data_inspect(
    file_path: Annotated[
        Optional[Path],
        typer.Option("--file", "-f", help="Path to Parquet file to inspect"),
    ] = None,
    fixture_path: Annotated[
        Optional[Path],
        typer.Option("--fixture", help="Path to JSON fixture file to validate and inspect"),
    ] = None,
) -> None:
    """Inspect and validate an OHLCV dataset or test fixture."""
    if file_path is None and fixture_path is None:
        console.print("[bold red]Error:[/bold red] Specify either --file or --fixture")
        raise typer.Exit(code=1)

    df: pd.DataFrame
    if fixture_path is not None:
        if not fixture_path.exists():
            console.print(f"[bold red]Fixture file not found:[/bold red] {fixture_path}")
            raise typer.Exit(code=1)
        with open(fixture_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        raw_df = pd.DataFrame(raw_data)
        console.print(f"Validating {len(raw_df)} records from fixture: {fixture_path}")
        df = PriceDatasetValidator.validate_dataframe(raw_df)
    else:
        assert file_path is not None
        df = read_parquet(file_path)

    # Show dataset summary
    summary_table = Table(box=box.ROUNDED, title="Dataset Summary")
    summary_table.add_column("Metric", style="bold cyan")
    summary_table.add_column("Value", style="white")

    summary_table.add_row("Total Records", str(len(df)))
    symbols = df["symbol"].unique().tolist() if "symbol" in df.columns else []
    summary_table.add_row("Symbols", ", ".join(symbols))
    if "trade_date" in df.columns:
        summary_table.add_row("Start Date", str(df["trade_date"].min()))
        summary_table.add_row("End Date", str(df["trade_date"].max()))

    console.print(summary_table)

    # Show sample rows
    preview = df.head(5)
    preview_table = Table(title="Sample Rows Preview (First 5)", box=box.SIMPLE_HEAVY)
    for col in preview.columns:
        preview_table.add_column(col, style="dim" if col == "index" else "white")

    for _, row in preview.iterrows():
        row_vals = [str(val) for val in row.values]
        preview_table.add_row(*row_vals)

    console.print(preview_table)


@data_app.command("fetch")
def data_fetch(
    symbol: Annotated[
        str,
        typer.Option("--symbol", "-s", help="PSX Ticker symbol to fetch (e.g. OGDC)"),
    ],
    source: Annotated[
        str,
        typer.Option(
            "--source",
            help="Ingestion source: 'composite', 'scs', 'yahoo', or 'dps'",
        ),
    ] = "composite",
    days: Annotated[
        int,
        typer.Option("--days", "-d", help="Lookback window in days (default: 30)"),
    ] = 30,
    start_date: Annotated[
        Optional[str],
        typer.Option("--start-date", help="Custom start date (YYYY-MM-DD)"),
    ] = None,
    end_date: Annotated[
        Optional[str],
        typer.Option("--end-date", help="Custom end date (YYYY-MM-DD)"),
    ] = None,
    save: Annotated[
        bool,
        typer.Option("--save/--no-save", help="Whether to save normalized data to storage"),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Fetch and validate without writing to disk"),
    ] = False,
) -> None:
    """Fetch historical market data from SCS Trade, Yahoo Finance, or PSX DPS."""

    from psx_predictor.collectors.base import BaseCollector
    from psx_predictor.collectors.composite import CompositeCollector
    from psx_predictor.collectors.dps_collector import DPSCollector
    from psx_predictor.collectors.scs_collector import SCSTradeCollector
    from psx_predictor.collectors.yahoo_collector import YahooCollector
    from psx_predictor.storage.parquet_io import write_parquet_atomic

    # Resolve dates
    resolved_end = datetime.date.fromisoformat(end_date) if end_date else datetime.date.today()
    resolved_start = (
        datetime.date.fromisoformat(start_date)
        if start_date
        else (resolved_end - datetime.timedelta(days=days))
    )

    clean_sym = symbol.strip().upper()
    console.print(
        f"Fetching [bold yellow]{clean_sym}[/bold yellow] via provider [cyan]'{source}'[/cyan] "
        f"({resolved_start} to {resolved_end})..."
    )

    collector: BaseCollector
    src_lower = source.lower()
    if src_lower == "scs":
        collector = SCSTradeCollector()
    elif src_lower == "yahoo":
        collector = YahooCollector()
    elif src_lower == "dps":
        collector = DPSCollector()
    elif src_lower == "composite":
        collector = CompositeCollector()
    else:
        console.print(
            f"[bold red]Unknown source:[/bold red] '{source}'. "
            "Choose 'composite', 'scs', 'yahoo', or 'dps'."
        )
        raise typer.Exit(code=1)

    try:
        df = collector.fetch_historical(
            symbol=clean_sym,
            start_date=resolved_start,
            end_date=resolved_end,
            save_raw_payload=not dry_run,
        )
    except Exception as e:
        console.print(f"[bold red]Fetch error:[/bold red] {e}")
        raise typer.Exit(code=1) from e

    # Summary table
    table = Table(title=f"Fetch Results for {clean_sym} ({collector.source_name})", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")

    table.add_row("Sessions Retrieved", str(len(df)))
    table.add_row("Date Bounds", f"{df['trade_date'].min()} to {df['trade_date'].max()}")
    table.add_row("Latest Close", f"PKR {df['close'].iloc[-1]:.2f}")
    table.add_row("Upper Lock Sessions", str(int(df["is_upper_lock"].sum())))
    table.add_row("Lower Lock Sessions", str(int(df["is_lower_lock"].sum())))

    console.print(table)

    # Save to processed storage if requested
    if save and not dry_run:
        cfg = load_config()
        paths = get_storage_paths(cfg.settings.data_dir)
        dest_file = paths["processed_prices"] / f"{clean_sym}.parquet"
        write_parquet_atomic(df, dest_file)
        console.print(f"[bold green]Saved processed Parquet to:[/bold green] {dest_file}")
    elif dry_run:
        console.print(
            "[dim yellow]Dry run active: No files saved to processed storage.[/dim yellow]"
        )

    # Preview
    preview = df.tail(5)
    preview_table = Table(title=f"Recent Sessions ({clean_sym})", box=box.SIMPLE_HEAVY)
    display_cols = [
        c
        for c in [
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "is_upper_lock",
            "is_lower_lock",
        ]
        if c in preview.columns
    ]
    for col in display_cols:
        preview_table.add_column(col)

    for _, row in preview.iterrows():
        row_vals = [str(row[col]) for col in display_cols]
        preview_table.add_row(*row_vals)

    console.print(preview_table)


@data_app.command("bootstrap")
def data_bootstrap(
    years: Annotated[
        int,
        typer.Option("--years", "-y", help="Historical lookback window in years"),
    ] = 5,
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated symbols (e.g. 'OGDC,PPL'). If omitted, runs all enabled.",
        ),
    ] = None,
    source: Annotated[
        str,
        typer.Option(
            "--source",
            help="Data source to use: 'composite', 'scs', 'yahoo', or 'dps'",
        ),
    ] = "composite",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate without writing files to disk"),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Overwrite existing processed datasets"),
    ] = True,
) -> None:
    """Bootstrap multi-year historical market data for configured PSX symbols."""
    from psx_predictor.collectors.base import BaseCollector
    from psx_predictor.collectors.composite import CompositeCollector
    from psx_predictor.collectors.dps_collector import DPSCollector
    from psx_predictor.collectors.scs_collector import SCSTradeCollector
    from psx_predictor.collectors.yahoo_collector import YahooCollector
    from psx_predictor.processing.pipeline import DataBootstrapPipeline

    collector: BaseCollector
    src_lower = source.lower()
    if src_lower == "scs":
        collector = SCSTradeCollector()
    elif src_lower == "yahoo":
        collector = YahooCollector()
    elif src_lower == "dps":
        collector = DPSCollector()
    elif src_lower == "composite":
        collector = CompositeCollector()
    else:
        console.print(
            f"[bold red]Unknown source:[/bold red] '{source}'. "
            "Choose 'composite', 'scs', 'yahoo', or 'dps'."
        )
        raise typer.Exit(code=1)

    target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None

    console.print(
        f"Starting historical bootstrap: [cyan]{years} years[/cyan] lookback | "
        f"Source: [yellow]'{collector.source_name}'[/yellow] | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    pipeline = DataBootstrapPipeline(collector=collector)
    universe_result = pipeline.bootstrap_universe(
        symbols=target_syms,
        years=years,
        dry_run=dry_run,
        overwrite=overwrite,
    )

    # Render summary table
    table = Table(title="Historical Bootstrap Execution Results", box=box.ROUNDED)
    table.add_column("Symbol", style="bold cyan")
    table.add_column("Status", justify="center")
    table.add_column("Records", justify="right")
    table.add_column("Date Span", justify="center")
    table.add_column("Locks (U/L)", justify="center")
    table.add_column("Dividends", justify="right")
    table.add_column("Duration", justify="right")

    for sym, res in universe_result.symbol_results.items():
        if res.status == "SUCCESS":
            status_style = "[bold green]SUCCESS[/bold green]"
        elif res.status == "SKIPPED":
            status_style = "[dim yellow]SKIPPED[/dim yellow]"
        else:
            status_style = f"[bold red]FAILED[/bold red] ({res.error_message})"

        span_str = f"{res.start_date} -> {res.end_date}" if res.start_date else "N/A"
        locks_str = f"{res.upper_locks} / {res.lower_locks}"
        table.add_row(
            sym,
            status_style,
            str(res.record_count),
            span_str,
            locks_str,
            str(res.dividend_events),
            f"{res.duration_seconds:.2f}s",
        )

    console.print(table)

    summary_panel = Panel(
        f"[bold]Total Symbols:[/bold] {universe_result.total_symbols}  |  "
        f"[bold green]Succeeded:[/bold green] {universe_result.successful_symbols}  |  "
        f"[bold yellow]Skipped:[/bold yellow] {universe_result.skipped_symbols}  |  "
        f"[bold red]Failed:[/bold red] {universe_result.failed_symbols}\n"
        f"[bold cyan]Total Records Ingested:[/bold cyan] {universe_result.total_records:,}",
        title="Bootstrap Summary",
        border_style="cyan",
    )
    console.print(summary_panel)

    if dry_run:
        console.print("[dim yellow]Dry run active: No files saved to disk.[/dim yellow]")
    else:
        manifest_file = pipeline.storage_paths["processed_prices"] / "bootstrap_manifest.json"
        if manifest_file.exists():
            console.print(f"[bold green]Saved run manifest to:[/bold green] {manifest_file}")


@data_app.command("audit")
def data_audit(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated symbols to audit. If omitted, audits all processed datasets.",
        ),
    ] = None,
    max_gap_days: Annotated[
        int,
        typer.Option(
            "--max-gap-days",
            "-g",
            help="Calendar days threshold to flag an anomalous gap (default: 4)",
        ),
    ] = 4,
    json_output: Annotated[
        Optional[Path],
        typer.Option("--json-output", help="Optional path to write audit report as JSON"),
    ] = None,
) -> None:
    """Audit processed datasets for completeness, trading calendar gaps, and anomalies."""
    from psx_predictor.processing.quality_report import DataQualityAuditor

    target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    auditor = DataQualityAuditor()

    # Single symbol audit
    if target_syms and len(target_syms) == 1:
        sym = target_syms[0]
        report = auditor.audit_symbol(sym, max_gap_days=max_gap_days)
        console.print(report.to_rich_table())

        if report.gaps:
            gap_table = Table(
                title=f"Detected Gaps (> {max_gap_days} days) for {sym}", box=box.SIMPLE_HEAVY
            )
            gap_table.add_column("Gap Interval", style="cyan")
            gap_table.add_column("Calendar Days", justify="right")
            gap_table.add_column("Missing Weekdays", justify="right", style="bold red")

            for g in report.gaps:
                gap_table.add_row(
                    f"{g.start_date} to {g.end_date}", str(g.calendar_days), str(g.missing_weekdays)
                )
            console.print(gap_table)

        if json_output:
            with open(json_output, "w", encoding="utf-8") as f:
                json.dump(report.to_dict(), f, indent=2)
            console.print(f"[bold green]Saved JSON report to:[/bold green] {json_output}")
        return

    # Multi-symbol universe audit
    universe_report = auditor.audit_universe(symbols=target_syms, max_gap_days=max_gap_days)
    console.print(universe_report.to_rich_table())

    summary_panel = Panel(
        f"[bold]Total Audited:[/bold] {universe_report.total_symbols}  |  "
        f"[bold green]Healthy:[/bold green] {universe_report.healthy_count}  |  "
        f"[bold yellow]Warning:[/bold yellow] {universe_report.warning_count}  |  "
        f"[bold red]Critical:[/bold red] {universe_report.critical_count}\n"
        f"[bold cyan]Total Analyzed Sessions:[/bold cyan] {universe_report.total_sessions:,}",
        title="Audit Universe Summary",
        border_style="cyan",
    )
    console.print(summary_panel)

    if json_output:
        with open(json_output, "w", encoding="utf-8") as f:
            json.dump(universe_report.to_dict(), f, indent=2)
        console.print(f"[bold green]Saved JSON report to:[/bold green] {json_output}")


@data_app.command("update")
def data_update(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated symbols to update (e.g. 'OGDC,PPL'). "
            "If omitted, runs all enabled.",
        ),
    ] = None,
    source: Annotated[
        str,
        typer.Option(
            "--source",
            help="Data source to query: 'composite', 'scs', 'yahoo', or 'dps'",
        ),
    ] = "composite",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Fetch and validate delta without writing to disk"),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force", "-f", help="Force querying provider even if latest date matches today"
        ),
    ] = False,
    auto_bootstrap: Annotated[
        bool,
        typer.Option(
            "--auto-bootstrap/--no-auto-bootstrap",
            help="Automatically bootstrap missing datasets",
        ),
    ] = True,
) -> None:
    """Incrementally update local market datasets with newest trading sessions."""
    from psx_predictor.collectors.base import BaseCollector
    from psx_predictor.collectors.composite import CompositeCollector
    from psx_predictor.collectors.dps_collector import DPSCollector
    from psx_predictor.collectors.scs_collector import SCSTradeCollector
    from psx_predictor.collectors.yahoo_collector import YahooCollector
    from psx_predictor.processing.updater import IncrementalUpdater

    collector: BaseCollector
    src_lower = source.lower()
    if src_lower == "scs":
        collector = SCSTradeCollector()
    elif src_lower == "yahoo":
        collector = YahooCollector()
    elif src_lower == "dps":
        collector = DPSCollector()
    elif src_lower == "composite":
        collector = CompositeCollector()
    else:
        console.print(
            f"[bold red]Unknown source:[/bold red] '{source}'. "
            "Choose 'composite', 'scs', 'yahoo', or 'dps'."
        )
        raise typer.Exit(code=1)

    target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None

    console.print(
        f"Starting incremental update | Source: [yellow]'{collector.source_name}'[/yellow] | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    updater = IncrementalUpdater(collector=collector)
    universe_result = updater.update_universe(
        symbols=target_syms,
        dry_run=dry_run,
        force=force,
        auto_bootstrap=auto_bootstrap,
    )

    # Render summary table
    table = Table(title="Incremental Daily Update Execution Results", box=box.ROUNDED)
    table.add_column("Symbol", style="bold cyan")
    table.add_column("Status", justify="center")
    table.add_column("Prev Latest", justify="center")
    table.add_column("New Latest", justify="center")
    table.add_column("Added", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Duration", justify="right")

    for sym, res in universe_result.symbol_results.items():
        if res.status == "UPDATED":
            status_style = "[bold green]UPDATED[/bold green]"
        elif res.status == "ALREADY_UP_TO_DATE":
            status_style = "[cyan]UP TO DATE[/cyan]"
        elif res.status == "BOOTSTRAPPED":
            status_style = "[bold magenta]BOOTSTRAPPED[/bold magenta]"
        else:
            status_style = f"[bold red]FAILED[/bold red] ({res.error_message})"

        prev_str = res.previous_latest_date or "None"
        new_str = res.new_latest_date or "None"
        table.add_row(
            sym,
            status_style,
            prev_str,
            new_str,
            str(res.records_added),
            str(res.total_records),
            f"{res.duration_seconds:.2f}s",
        )

    console.print(table)

    summary_panel = Panel(
        f"[bold]Total Symbols:[/bold] {universe_result.total_symbols}  |  "
        f"[bold green]Updated:[/bold green] {universe_result.updated_symbols}  |  "
        f"[cyan]Up To Date:[/cyan] {universe_result.up_to_date_symbols}  |  "
        f"[bold magenta]Bootstrapped:[/bold magenta] {universe_result.bootstrapped_symbols}  |  "
        f"[bold red]Failed:[/bold red] {universe_result.failed_symbols}\n"
        f"[bold cyan]Total New Records Added:[/bold cyan] {universe_result.total_records_added:,}",
        title="Update Summary",
        border_style="cyan",
    )
    console.print(summary_panel)

    if dry_run:
        console.print("[dim yellow]Dry run active: No files modified on disk.[/dim yellow]")
    else:
        manifest_file = updater.storage_paths["processed_prices"] / "update_manifest.json"
        if manifest_file.exists():
            console.print(f"[bold green]Saved update manifest to:[/bold green] {manifest_file}")

    if universe_result.failed_symbols and not dry_run:
        # Non-zero exit so callers (scripts, the dashboard's Update button) see the failure.
        raise typer.Exit(code=1)


@data_app.command("corporate-actions")
def data_corporate_actions(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated symbols (default: every stock in the universe)",
        ),
    ] = None,
    show: Annotated[
        bool,
        typer.Option("--show", help="Only list the saved actions; do not fetch"),
    ] = False,
) -> None:
    """Fetch split, bonus and dividend history from Yahoo Finance and save it locally.

    Prices are adjusted with it the next time features, backtests or updates read them.
    The daily pipeline also refreshes it about once a week.
    """
    from psx_predictor.processing.known_actions import (
        fetch_yahoo_actions,
        load_known_actions,
        save_actions,
    )

    cfg = load_config()
    syms = (
        [s.strip().upper() for s in symbols.split(",") if s.strip()]
        if symbols
        else [s.symbol for s in cfg.stocks]
    )
    if not show:
        with console.status(f"Fetching corporate actions for {len(syms)} stocks from Yahoo..."):
            fetched, missing = fetch_yahoo_actions(syms)
        if fetched.empty:
            console.print(
                "[bold red]Yahoo returned nothing; the saved table is unchanged.[/bold red]"
            )
            raise typer.Exit(code=1)
        covered = sorted(set(fetched["symbol"]))
        path = save_actions(fetched, Path(cfg.settings.data_dir), replace_symbols=covered)
        console.print(
            f"[green]Saved {len(fetched)} actions for {len(covered)} stocks to {path}[/green]"
        )
        if missing:
            console.print(
                f"[yellow]Yahoo has nothing for {', '.join(missing)}. Add their bonus issues "
                "and dividends by hand in config/corporate_actions.yaml if needed.[/yellow]"
            )

    table = Table(title="Recorded corporate actions", box=box.ROUNDED)
    for col in ("Stock", "Splits / bonus issues", "Dividends", "Latest dividend", "Sources"):
        table.add_column(col, justify="left")
    for sym in syms:
        acts = load_known_actions(sym, Path(cfg.settings.data_dir))
        splits = acts[acts["kind"] == "split"]
        divs = acts[acts["kind"] == "dividend"]
        split_txt = ", ".join(
            f"{d} x{v:g}" for d, v in zip(splits["ex_date"], splits["value"], strict=True)
        )
        last_div = f"{divs['ex_date'].iloc[-1]} ({divs['value'].iloc[-1]:g})" if len(divs) else "-"
        table.add_row(
            sym,
            split_txt or "-",
            str(len(divs)),
            last_div,
            ", ".join(sorted(set(acts["source"]))) or "none",
        )
    console.print(table)


data_app.command("kmi30")(kmi30_cmd)
