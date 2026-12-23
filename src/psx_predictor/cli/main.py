"""Main entrypoint for the PSX Predictor Typer CLI."""

import datetime
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Optional

import pandas as pd
import typer
from loguru import logger
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psx_predictor import __version__
from psx_predictor.cli.flows import flows_app
from psx_predictor.cli.kmi30 import kmi30_cmd
from psx_predictor.cli.paper import paper_app
from psx_predictor.cli.quant import quant_app
from psx_predictor.cli.shared_model import shared_test_cmd, shared_train_cmd
from psx_predictor.cli.smart_money import smart_money_app
from psx_predictor.config.loader import load_config
from psx_predictor.storage.duckdb_client import DuckDBClient
from psx_predictor.storage.parquet_io import read_parquet
from psx_predictor.storage.paths import ensure_directories, get_storage_paths
from psx_predictor.storage.schemas import PriceDatasetValidator

if TYPE_CHECKING:
    from psx_predictor.research.requests import RequestQueue
    from psx_predictor.research.store import ResearchStore

app = typer.Typer(
    name="psx",
    help="Pakistan Stock Exchange (PSX) Prediction and Analytics Platform CLI",
    add_completion=False,
    no_args_is_help=True,
)
config_app = typer.Typer(help="Manage and inspect platform configuration")
storage_app = typer.Typer(help="Manage and inspect local analytical storage & DuckDB")
data_app = typer.Typer(help="Inspect, validate, and query market datasets")
features_app = typer.Typer(help="Calculate and manage engineered feature stores")
model_app = typer.Typer(help="Train, evaluate, and benchmark predictive models")
predict_app = typer.Typer(
    help="Generate and audit live market predictions",
    invoke_without_command=True,
)
news_app = typer.Typer(help="Collect and inspect financial news and PSX announcements")
macro_app = typer.Typer(help="Manage macroeconomic indicators (SBP, FX, Brent, CPI)")
api_app = typer.Typer(help="Manage and serve the REST API")
schedule_app = typer.Typer(help="Manage automated daily pipeline schedules")
health_app = typer.Typer(
    help="System health, probability calibration, and feature drift diagnostics"
)
research_app = typer.Typer(help="List, validate, and inspect stock research files")

app.add_typer(config_app, name="config")
app.add_typer(storage_app, name="storage")
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(model_app, name="model")
app.add_typer(predict_app, name="predict")
app.add_typer(news_app, name="news")
app.add_typer(macro_app, name="macro")
app.add_typer(api_app, name="api")
app.add_typer(schedule_app, name="schedule")
app.add_typer(health_app, name="health")
app.add_typer(research_app, name="research")
app.add_typer(quant_app, name="quant")
app.add_typer(smart_money_app, name="smartmoney")
app.add_typer(flows_app, name="flows")
app.add_typer(paper_app, name="paper")

console = Console()


@app.command()
def version() -> None:
    """Show the currently installed PSX Predictor version."""
    console.print(f"[bold green]PSX Predictor[/bold green] version [cyan]{__version__}[/cyan]")


@config_app.command("show")
def config_show(
    config_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--config-dir",
            "-c",
            help="Path to custom directory containing configuration YAML files",
        ),
    ] = None,
) -> None:
    """Display active application settings and configured PSX stock universe."""
    try:
        cfg = load_config(config_dir)
    except Exception as e:
        console.print(f"[bold red]Error loading configuration:[/bold red] {e}")
        raise typer.Exit(code=1) from e

    # 1. Application Settings Panel
    settings_table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    settings_table.add_column("Key", style="bold cyan")
    settings_table.add_column("Value", style="white")

    settings_table.add_row("Root Data Dir", str(cfg.settings.data_dir))
    settings_table.add_row("Raw Data Dir", str(cfg.settings.raw_dir))
    settings_table.add_row("Processed Data Dir", str(cfg.settings.processed_dir))
    settings_table.add_row("Features Dir", str(cfg.settings.features_dir))
    settings_table.add_row("Predictions Dir", str(cfg.settings.predictions_dir))
    settings_table.add_row("Models Dir", str(cfg.settings.models_dir))
    settings_table.add_row("Reports Dir", str(cfg.settings.reports_dir))
    settings_table.add_row("Log Level", cfg.settings.log_level)
    settings_table.add_row("Timezone", cfg.settings.timezone)

    console.print(
        Panel(
            settings_table,
            title="[bold green]PSX Predictor — Active Settings[/bold green]",
            border_style="green",
        )
    )

    # 2. Stock Universe Table
    stock_table = Table(
        title="Configured PSX Stock Universe",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    stock_table.add_column("#", justify="right", style="dim")
    stock_table.add_column("Symbol", style="bold yellow")
    stock_table.add_column("Name", style="white")
    stock_table.add_column("Sector", style="cyan")
    stock_table.add_column("Yahoo Ticker", style="blue")
    stock_table.add_column("Status", justify="center")

    for idx, s in enumerate(cfg.stocks, 1):
        status = "[bold green]ENABLED[/bold green]" if s.enabled else "[dim red]DISABLED[/dim red]"
        stock_table.add_row(str(idx), s.symbol, s.name, s.sector, s.yahoo_ticker, status)

    console.print(stock_table)

    total = len(cfg.stocks)
    enabled = len(cfg.get_enabled_stocks())
    console.print(
        f"[dim]Universe summary: [bold]{enabled}[/bold] active / "
        f"[bold]{total}[/bold] total stocks configured.[/dim]\n"
    )


@storage_app.command("init")
def storage_init(
    base_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--base-dir",
            "-d",
            help="Base directory for analytical data storage (defaults to config settings)",
        ),
    ] = None,
) -> None:
    """Initialize all standard local analytical storage directories."""
    cfg = load_config()
    target_dir = base_dir or cfg.settings.data_dir

    paths = ensure_directories(target_dir)

    table = Table(title="Initialized Storage Directories", box=box.ROUNDED)
    table.add_column("Storage Key", style="cyan")
    table.add_column("Path", style="green")
    table.add_column("Status", style="bold green", justify="center")

    for key, path in paths.items():
        table.add_row(key, str(path), "READY")

    console.print(table)
    console.print(f"[bold green]Storage successfully initialized at:[/bold green] {target_dir}\n")


@storage_app.command("status")
def storage_status(
    base_dir: Annotated[
        Optional[Path],
        typer.Option("--base-dir", "-d", help="Base directory for analytical data storage"),
    ] = None,
) -> None:
    """Check storage directory structure and DuckDB query engine status."""
    cfg = load_config()
    target_dir = base_dir or cfg.settings.data_dir
    paths = get_storage_paths(target_dir)

    table = Table(title=f"Storage Status — '{target_dir}'", box=box.ROUNDED)
    table.add_column("Subsystem", style="cyan")
    table.add_column("Path", style="dim")
    table.add_column("Exists", justify="center")
    table.add_column("Parquet Files", justify="right")

    for key, p in paths.items():
        exists = p.exists()
        parquet_count = len(list(p.glob("*.parquet"))) if exists and p.is_dir() else 0
        exists_str = "[green]YES[/green]" if exists else "[red]NO[/red]"
        table.add_row(key, str(p), exists_str, str(parquet_count))

    console.print(table)

    # Verify DuckDB connectivity
    try:
        with DuckDBClient() as db:
            ver = db.query("SELECT version() as ver").iloc[0]["ver"]
            console.print(f"[bold green]DuckDB Engine:[/bold green] Connected (version {ver})")
    except Exception as e:
        console.print(f"[bold red]DuckDB Engine Error:[/bold red] {e}")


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
    import datetime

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


@model_app.command("train")
def model_train(
    symbol: Annotated[
        str,
        typer.Option("--symbol", "-s", help="PSX ticker symbol (e.g. OGDC)"),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "--model-type",
            "-m",
            help=(
                "Model family: 'all', 'baselines', 'logistic', "
                "'random_forest', 'xgboost', 'trees', 'ensemble', 'stacking'"
            ),
        ),
    ] = "all",
    target: Annotated[
        str,
        typer.Option(
            "--target",
            "-t",
            help="Prediction target column (e.g. 'target_next_day_dir')",
        ),
    ] = "target_next_day_dir",
    split_ratio: Annotated[
        float,
        typer.Option(
            "--split-ratio",
            "-r",
            help="Chronological train split ratio between 0.1 and 0.95 (default: 0.8)",
        ),
    ] = 0.8,
    save: Annotated[
        bool,
        typer.Option(
            "--save/--no-save",
            help="Persist fitted model artifacts to analytical storage",
        ),
    ] = False,
) -> None:
    """Train and evaluate baseline, linear, and tree models on strict chronological split."""
    from psx_predictor.models.evaluation import display_evaluation_table
    from psx_predictor.models.trainer import ModelTrainer

    clean_sym = symbol.strip().upper()
    console.print(
        f"Initiating model benchmark for [bold cyan]{clean_sym}[/bold cyan] | "
        f"Family: [yellow]{model}[/yellow] | Target: [magenta]{target}[/magenta] | "
        f"Train Split: [green]{split_ratio:.0%}[/green]"
    )

    trainer = ModelTrainer()
    try:
        results = trainer.train_and_evaluate(
            symbol=clean_sym,
            model_type=model.lower(),
            target_col=target,
            train_ratio=split_ratio,
            save_models=save,
        )
    except FileNotFoundError as fnf:
        console.print(f"[bold red]Data Error:[/bold red] {fnf}")
        raise typer.Exit(code=1) from fnf
    except Exception as exc:
        console.print(f"[bold red]Training Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    display_evaluation_table(results=results, symbol=clean_sym, console=console)


@model_app.command("compare")
def model_compare(
    symbol: Annotated[
        str,
        typer.Option("--symbol", "-s", help="PSX ticker symbol (e.g. OGDC)"),
    ],
    target: Annotated[
        str,
        typer.Option(
            "--target",
            "-t",
            help="Prediction target column (e.g. 'target_next_day_dir')",
        ),
    ] = "target_next_day_dir",
    split_ratio: Annotated[
        float,
        typer.Option(
            "--split-ratio",
            "-r",
            help="Chronological train split ratio (default: 0.8)",
        ),
    ] = 0.8,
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
) -> None:
    """Benchmark all models (baselines, logistic, trees) on identical out-of-sample data."""
    from psx_predictor.models.comparator import ModelComparator, display_comparison_table

    clean_sym = symbol.strip().upper()
    console.print(
        f"Initiating multi-model benchmark for [bold cyan]{clean_sym}[/bold cyan] | "
        f"Target: [magenta]{target}[/magenta] | Train Split: [green]{split_ratio:.0%}[/green]"
    )

    comparator = ModelComparator()
    try:
        summaries = comparator.compare_universe(
            symbol=clean_sym,
            target_col=target,
            train_ratio=split_ratio,
            initial_cash=initial_cash,
            risk_free_rate=rf_rate,
        )
    except FileNotFoundError as fnf:
        console.print(f"[bold red]Data Error:[/bold red] {fnf}")
        raise typer.Exit(code=1) from fnf
    except Exception as exc:
        console.print(f"[bold red]Comparison Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    display_comparison_table(summaries=summaries, symbol=clean_sym, console=console)


model_app.command("shared-test")(shared_test_cmd)
model_app.command("shared-train")(shared_train_cmd)


@model_app.command("ablation")
def model_ablation(
    symbol: Annotated[
        str,
        typer.Option("--symbol", "-s", help="PSX ticker symbol (e.g. OGDC)"),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model family: 'logistic', 'rf' (Random Forest), or 'xgb' (XGBoost)",
        ),
    ] = "logistic",
    target: Annotated[
        str,
        typer.Option(
            "--target",
            "-t",
            help="Prediction target column (e.g. 'target_next_day_dir')",
        ),
    ] = "target_next_day_dir",
    split_ratio: Annotated[
        float,
        typer.Option(
            "--split-ratio",
            "-r",
            help="Chronological train split ratio (default: 0.8)",
        ),
    ] = 0.8,
    rf_rate: Annotated[
        float,
        typer.Option(
            "--rf-rate",
            help="Annual risk-free benchmark rate (default: 0.15 for 15% SBP policy rate)",
        ),
    ] = 0.15,
) -> None:
    """Run empirical ablation study measuring contributions of News and Macro modalities."""
    from psx_predictor.features.ablations import AblationStudyRunner

    clean_sym = symbol.strip().upper()
    console.print(
        f"Initiating empirical ablation study for [bold cyan]{clean_sym}[/bold cyan] | "
        f"Model: [yellow]{model.upper()}[/yellow] | Target: [magenta]{target}[/magenta] | "
        f"Train Split: [green]{split_ratio:.0%}[/green]"
    )

    runner = AblationStudyRunner()
    try:
        results = runner.run_ablation_study(
            symbol=clean_sym,
            model_name=model,
            target_col=target,
            train_ratio=split_ratio,
            risk_free_rate=rf_rate,
        )
    except FileNotFoundError as fnf:
        console.print(f"[bold red]Data Error:[/bold red] {fnf}")
        raise typer.Exit(code=1) from fnf
    except Exception as exc:
        console.print(f"[bold red]Ablation Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    runner.display_ablation_table(results=results, symbol=clean_sym, console=console)


@app.command("backtest")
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


def _generate_prediction_cli(
    symbol: str,
    model: str = "shared",
    target: str = "target_next_day_dir",
    save: bool = True,
) -> None:
    from psx_predictor.predictions.predictor import LivePredictor

    clean_sym = symbol.strip().upper()
    console.print(
        f"Generating live forecast for [bold cyan]{clean_sym}[/bold cyan] | "
        f"Model: [yellow]{model}[/yellow] | Target: [magenta]{target}[/magenta]"
    )

    predictor = LivePredictor()
    try:
        record = predictor.generate_prediction(
            symbol=clean_sym,
            model_name=model,
            target_col=target,
            log_to_registry=save,
        )
    except FileNotFoundError as fnf:
        console.print(f"[bold red]Data Error:[/bold red] {fnf}")
        raise typer.Exit(code=1) from fnf
    except Exception as exc:
        console.print(f"[bold red]Prediction Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(
        title=f"Live Prediction: {record.symbol} (Target Date: {record.target_date})",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Property", style="bold white")
    table.add_column("Value", style="bold green")

    table.add_row("Prediction ID", record.prediction_id)
    table.add_row("Ticker Symbol", record.symbol)
    table.add_row("Target Session Date", record.target_date)
    table.add_row("Model Architecture", record.model_name)
    table.add_row("Probability (Up)", f"{record.up_probability:.1%}")

    sig_color = (
        "green" if record.signal == "BUY" else ("red" if record.signal == "SELL" else "yellow")
    )
    table.add_row("Directional Signal", f"[bold {sig_color}]{record.signal}[/bold {sig_color}]")
    table.add_row("Signal Confidence", f"{record.confidence:.1%}")
    table.add_row("Top Feature Drivers", record.drivers_json)
    if record.research_json and record.research_json != "{}":
        table.add_row("Research Snapshot", record.research_json)
    status_str = (
        "[bold green]REGISTERED (predictions.parquet)[/bold green]"
        if save
        else "[dim yellow]EPHEMERAL (Not logged)[/dim yellow]"
    )
    table.add_row("Registry Status", status_str)

    console.print()
    console.print(table)
    console.print()


@predict_app.callback(invoke_without_command=True)
def predict_main(
    ctx: typer.Context,
    symbol: Annotated[
        Optional[str],
        typer.Option("--symbol", "-s", help="PSX ticker symbol (e.g. OGDC)"),
    ] = None,
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="'shared' (one model for all stocks), or this stock alone: 'xgboost', "
            "'random_forest', 'logistic'",
        ),
    ] = "shared",
    target: Annotated[
        str,
        typer.Option(
            "--target",
            "-t",
            help="Prediction target column (default: 'target_next_day_dir')",
        ),
    ] = "target_next_day_dir",
    save: Annotated[
        bool,
        typer.Option(
            "--save/--no-save",
            help="Persist prediction to predictions registry",
        ),
    ] = True,
) -> None:
    """Generate next-session directional prediction for a given symbol."""
    if ctx.invoked_subcommand is not None:
        return

    if not symbol:
        console.print(
            "[bold red]Error:[/bold red] Specify --symbol (e.g. `psx predict --symbol OGDC`).\n"
            "Run `psx predict --help` for available subcommands."
        )
        raise typer.Exit(code=1)

    _generate_prediction_cli(symbol=symbol, model=model, target=target, save=save)


@predict_app.command("generate")
def predict_generate(
    symbol: Annotated[
        str,
        typer.Option("--symbol", "-s", help="PSX ticker symbol (e.g. OGDC)"),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="'shared' (one model for all stocks), or this stock alone: 'xgboost', "
            "'random_forest', 'logistic'",
        ),
    ] = "shared",
    target: Annotated[
        str,
        typer.Option(
            "--target",
            "-t",
            help="Prediction target column (default: 'target_next_day_dir')",
        ),
    ] = "target_next_day_dir",
    save: Annotated[
        bool,
        typer.Option(
            "--save/--no-save",
            help="Persist prediction to predictions registry",
        ),
    ] = True,
) -> None:
    """Explicit command to generate and register a market forecast."""
    _generate_prediction_cli(symbol=symbol, model=model, target=target, save=save)


@predict_app.command("audit")
def predict_audit(
    symbol: Annotated[
        Optional[str],
        typer.Option(
            "--symbol",
            "-s",
            help="Filter audit to a specific ticker symbol (e.g. OGDC).",
        ),
    ] = None,
) -> None:
    """Reconcile unverified past forecasts against actual market closes and compute Brier scores."""
    from psx_predictor.predictions.auditor import PredictionAuditor, display_audit_report

    clean_sym = symbol.strip().upper() if symbol else None
    sym_msg = f" for [bold cyan]{clean_sym}[/bold cyan]" if clean_sym else " across universe"
    console.print(f"Initiating prediction registry audit and outcome reconciliation{sym_msg}...")

    auditor = PredictionAuditor()
    try:
        predictions_df, summary = auditor.reconcile(symbol=clean_sym)
    except Exception as exc:
        console.print(f"[bold red]Audit Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    display_audit_report(summary=summary, predictions_df=predictions_df, console=console)


@news_app.command("fetch")
def news_fetch(
    source: Annotated[
        str,
        typer.Option(
            "--source",
            "-s",
            help="Collection source: 'all', 'rss', or 'dps'",
        ),
    ] = "all",
    symbol: Annotated[
        Optional[str],
        typer.Option(
            "--symbol",
            help="Optional ticker symbol for DPS announcements (e.g. OGDC)",
        ),
    ] = None,
    count: Annotated[
        int,
        typer.Option(
            "--count",
            "-c",
            help="Number of announcements to query from DPS (default: 50)",
        ),
    ] = 50,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Fetch and parse without persisting to storage",
        ),
    ] = False,
) -> None:
    """Fetch raw financial news feeds and/or PSX official corporate announcements."""
    from psx_predictor.news.dps_announcements import DPSAnnouncementsCollector
    from psx_predictor.news.rss_collector import RSSNewsCollector

    src_lower = source.strip().lower()
    if src_lower not in ("all", "rss", "dps"):
        console.print(
            f"[bold red]Unknown source:[/bold red] '{source}'. Choose 'all', 'rss', or 'dps'."
        )
        raise typer.Exit(code=1)

    console.print(
        f"Starting news & announcements ingestion | Source: [yellow]'{source}'[/yellow] | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    if src_lower in ("all", "rss"):
        console.print("[bold cyan]Fetching Financial News RSS Feeds...[/bold cyan]")
        rss_col = RSSNewsCollector()
        rss_res = rss_col.fetch_all(dry_run=dry_run)

        table = Table(title="RSS Financial News Collection Summary", box=box.ROUNDED)
        table.add_column("Feed Source", style="cyan")
        table.add_column("Items Extracted", justify="right")

        for feed_name, n_items in rss_res.feed_stats.items():
            table.add_row(feed_name, str(n_items))

        table.add_section()
        table.add_row(
            "[bold white]Total Fetched[/bold white]",
            f"[bold]{rss_res.total_fetched}[/bold]",
        )
        table.add_row(
            "[bold green]New Added (Deduplicated)[/bold green]",
            f"[bold green]{rss_res.new_articles_added}[/bold green]",
        )
        table.add_row(
            "[dim yellow]Duplicates Skipped[/dim yellow]",
            f"[dim yellow]{rss_res.duplicates_skipped}[/dim yellow]",
        )
        console.print(table)

        if rss_res.articles:
            preview_table = Table(title="Latest Articles Preview", box=box.SIMPLE_HEAVY)
            preview_table.add_column("Source", style="cyan")
            preview_table.add_column("Headline", style="white")
            preview_table.add_column("Published", style="dim")

            for art in rss_res.articles[:5]:
                preview_table.add_row(art.source, art.headline[:70], art.published_at[:19])
            console.print(preview_table)

    if src_lower in ("all", "dps"):
        sym_str = f" for '{symbol.upper()}'" if symbol else " across universe"
        console.print(
            f"[bold cyan]Fetching Official PSX Corporate Announcements{sym_str}...[/bold cyan]"
        )
        dps_col = DPSAnnouncementsCollector()
        dps_res = dps_col.fetch_announcements(symbol=symbol, count=count, dry_run=dry_run)

        dps_table = Table(title="PSX DPS Announcements Summary", box=box.ROUNDED)
        dps_table.add_column("Metric", style="cyan")
        dps_table.add_column("Value", justify="right", style="bold white")

        dps_table.add_row("Symbol Filter", str(dps_res.symbol_filter or "ALL"))
        dps_table.add_row("Total Fetched from DPS", str(dps_res.total_fetched))
        dps_table.add_row(
            "[bold green]New Announcements Added[/bold green]",
            f"[bold green]{dps_res.new_announcements_added}[/bold green]",
        )
        dps_table.add_row(
            "[dim yellow]Duplicates Skipped[/dim yellow]",
            f"[dim yellow]{dps_res.duplicates_skipped}[/dim yellow]",
        )
        console.print(dps_table)

        if dps_res.announcements:
            ann_preview = Table(title="Recent PSX Announcements Preview", box=box.SIMPLE_HEAVY)
            ann_preview.add_column("Date/Time", style="dim")
            ann_preview.add_column("Symbol", style="bold yellow")
            ann_preview.add_column("Company", style="cyan")
            ann_preview.add_column("Subject / Title", style="white")
            ann_preview.add_column("Doc", justify="center")

            for ann in dps_res.announcements[:5]:
                has_doc = "[green]PDF[/green]" if ann.document_url else "[dim]-[/dim]"
                ann_preview.add_row(
                    f"{ann.announcement_date} {ann.announcement_time}",
                    ann.symbol,
                    ann.company_name[:25],
                    ann.title[:45],
                    has_doc,
                )
            console.print(ann_preview)


@news_app.command("process")
def news_process(
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Extract NLP signals without persisting to storage",
        ),
    ] = False,
) -> None:
    """Extract entities, event categories, and financial sentiment from collected texts."""
    from psx_predictor.news.processor import NewsNLPProcessor

    console.print(
        "Starting news & announcements NLP signal extraction | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    processor = NewsNLPProcessor()
    res = processor.process_all(dry_run=dry_run)

    # 1. Summary table
    table = Table(title="News NLP Signal Extraction Summary", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold white")

    table.add_row("Raw News Articles Inspected", str(res.total_news_inspected))
    table.add_row("Raw Announcements Inspected", str(res.total_announcements_inspected))
    table.add_row(
        "[bold green]New Structured Signals Created[/bold green]",
        f"[bold green]{res.new_signals_created}[/bold green]",
    )
    table.add_row(
        "[dim yellow]Duplicates Skipped[/dim yellow]",
        f"[dim yellow]{res.duplicates_skipped}[/dim yellow]",
    )
    console.print()
    console.print(table)

    # 2. Event category breakdown
    if res.category_distribution:
        cat_table = Table(title="Event Categories Breakdown", box=box.ROUNDED)
        cat_table.add_column("Event Category", style="bold magenta")
        cat_table.add_column("Occurrences", justify="right", style="white")

        for cat, count in sorted(
            res.category_distribution.items(), key=lambda x: x[1], reverse=True
        ):
            cat_table.add_row(cat, str(count))
        console.print()
        console.print(cat_table)

    # 3. Sentiment breakdown
    if res.sentiment_distribution:
        sent_table = Table(title="Sentiment Polarity Breakdown", box=box.ROUNDED)
        sent_table.add_column("Sentiment Label", style="bold white")
        sent_table.add_column("Signals Count", justify="right")

        for label in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
            cnt = res.sentiment_distribution.get(label, 0)
            color = "green" if label == "POSITIVE" else ("red" if label == "NEGATIVE" else "yellow")
            sent_table.add_row(f"[{color}]{label}[/{color}]", f"[{color}]{cnt}[/{color}]")
        console.print()
        console.print(sent_table)

    # 4. Preview sample signals
    if res.signals:
        preview_table = Table(
            title="Sample Processed Signals Preview (Latest 5)", box=box.SIMPLE_HEAVY
        )
        preview_table.add_column("Symbol", style="bold cyan")
        preview_table.add_column("Category", style="magenta")
        preview_table.add_column("Sentiment", justify="center")
        preview_table.add_column("Score", justify="right")
        preview_table.add_column("Headline", style="white")

        for sig in res.signals[:5]:
            color = (
                "green"
                if sig.sentiment_label == "POSITIVE"
                else ("red" if sig.sentiment_label == "NEGATIVE" else "yellow")
            )
            preview_table.add_row(
                sig.primary_symbol or "MACRO",
                sig.event_category,
                f"[{color}]{sig.sentiment_label}[/{color}]",
                f"{sig.sentiment_score:+.2f}",
                sig.headline[:55],
            )
        console.print()
        console.print(preview_table)
        console.print()


@news_app.command("align")
def news_align(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help=(
                "Comma-separated stock symbols (e.g. 'OGDC,PPL') to compute "
                "daily session features for. Defaults to all active universe symbols."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Compute market session alignments without writing to disk",
        ),
    ] = False,
) -> None:
    """Align processed news to PSX market sessions and generate point-in-time daily features."""
    from psx_predictor.news.session_aligner import NewsSessionAligner

    target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    console.print(
        Panel.fit(
            "[bold cyan]PSX Market Session News Aligner (Zero Lookahead)[/bold cyan]\n"
            f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'} | "
            f"Target Symbols: {', '.join(target_syms) if target_syms else 'All Active Universe'}",
            border_style="cyan",
        )
    )

    aligner = NewsSessionAligner()
    summary = aligner.align_and_persist(target_symbols=target_syms, dry_run=dry_run)

    if summary.total_signals_aligned == 0:
        console.print(
            "[bold yellow]No signals aligned.[/bold yellow] "
            "Please run `psx news fetch` and `psx news process` first."
        )
        return

    # Summary Table
    res_table = Table(title="PSX Market Session Alignment Summary", box=box.ROUNDED)
    res_table.add_column("Metric", style="bold cyan")
    res_table.add_column("Value", justify="right", style="bold green")

    res_table.add_row("Total Signals Aligned", f"{summary.total_signals_aligned:,}")
    res_table.add_row(
        "Intraday Signals (Rolled to Next Window)", f"{summary.intraday_signals_count:,}"
    )
    res_table.add_row("Off-Hours / Pre-Market Signals", f"{summary.after_hours_signals_count:,}")
    res_table.add_row("Trading Sessions Covered", f"{summary.trading_dates_covered}")
    res_table.add_row(
        "Session Date Span", f"{summary.earliest_session} -> {summary.latest_session}"
    )
    res_table.add_row("Daily Feature Records Generated", f"{summary.daily_feature_records:,}")
    res_table.add_row("Symbols Enriched", f"{len(summary.symbols_covered)}")

    console.print()
    console.print(res_table)

    # Breakdown by Session Type
    if summary.session_type_distribution:
        breakdown_table = Table(title="Session Window Distribution", box=box.SIMPLE_HEAVY)
        breakdown_table.add_column("Session Window Type", style="bold magenta")
        breakdown_table.add_column("Signals Count", justify="right", style="cyan")

        for s_type, cnt in sorted(
            summary.session_type_distribution.items(), key=lambda x: x[1], reverse=True
        ):
            breakdown_table.add_row(s_type, str(cnt))

        console.print()
        console.print(breakdown_table)

    console.print(
        "\n[bold green]SUCCESS: Market session alignment completed "
        "with zero lookahead bias![/bold green]\n"
    )


@news_app.command("status")
def news_status() -> None:
    """Display inventory of collected raw news articles and official announcements."""
    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    news_file = paths["raw_news"] / "news.parquet"
    ann_file = paths["raw_announcements"] / "announcements.parquet"
    signals_file = paths["processed_news"] / "news_signals.parquet"
    aligned_file = paths["processed_news"] / "aligned_signals.parquet"
    features_dir = paths.get("features_news", paths["root"] / "features" / "news")
    features_file = features_dir / "daily_news_features.parquet"

    status_table = Table(title="News & Corporate Announcements Storage Status", box=box.ROUNDED)
    status_table.add_column("Dataset", style="bold cyan", no_wrap=True)
    status_table.add_column("File", style="dim", no_wrap=True)
    status_table.add_column("Records", justify="right", style="bold green")
    status_table.add_column("Date Span", justify="center", no_wrap=True)
    status_table.add_column("Entities", justify="center", no_wrap=True)

    if news_file.exists():
        news_df = read_parquet(news_file)
        n_news = len(news_df)
        news_span = (
            f"{news_df['published_at'].min()[:10]} -> {news_df['published_at'].max()[:10]}"
            if not news_df.empty and "published_at" in news_df.columns
            else "N/A"
        )
        n_src = (
            str(news_df["source"].nunique())
            if not news_df.empty and "source" in news_df.columns
            else "0"
        )
        status_table.add_row(
            "Financial RSS News", news_file.name, str(n_news), news_span, f"{n_src} sources"
        )
    else:
        status_table.add_row("Financial RSS News", news_file.name, "0", "N/A", "0 sources")

    if ann_file.exists():
        ann_df = read_parquet(ann_file)
        n_ann = len(ann_df)
        ann_span = (
            f"{ann_df['announcement_date'].min()} -> {ann_df['announcement_date'].max()}"
            if not ann_df.empty and "announcement_date" in ann_df.columns
            else "N/A"
        )
        n_sym = (
            str(ann_df["symbol"].nunique())
            if not ann_df.empty and "symbol" in ann_df.columns
            else "0"
        )
        status_table.add_row(
            "PSX Announcements", ann_file.name, str(n_ann), ann_span, f"{n_sym} symbols"
        )
    else:
        status_table.add_row("PSX Announcements", ann_file.name, "0", "N/A", "0 symbols")

    if signals_file.exists():
        sig_df = read_parquet(signals_file)
        n_sig = len(sig_df)
        sig_span = (
            f"{sig_df['published_at'].min()[:10]} -> {sig_df['published_at'].max()[:10]}"
            if not sig_df.empty and "published_at" in sig_df.columns
            else "N/A"
        )
        n_sig_sym = (
            str(sig_df["primary_symbol"].dropna().nunique())
            if not sig_df.empty and "primary_symbol" in sig_df.columns
            else "0"
        )
        status_table.add_row(
            "Processed News Signals",
            signals_file.name,
            str(n_sig),
            sig_span,
            f"{n_sig_sym} symbols",
        )
    else:
        status_table.add_row("Processed News Signals", signals_file.name, "0", "N/A", "0 symbols")

    if aligned_file.exists():
        al_df = read_parquet(aligned_file)
        n_al = len(al_df)
        al_span = (
            f"{al_df['session_target_date'].min()} -> {al_df['session_target_date'].max()}"
            if not al_df.empty and "session_target_date" in al_df.columns
            else "N/A"
        )
        n_al_sym = (
            str(al_df["primary_symbol"].dropna().nunique())
            if not al_df.empty and "primary_symbol" in al_df.columns
            else "0"
        )
        status_table.add_row(
            "Aligned News Signals",
            aligned_file.name,
            str(n_al),
            al_span,
            f"{n_al_sym} symbols",
        )
    else:
        status_table.add_row("Aligned News Signals", aligned_file.name, "0", "N/A", "0 symbols")

    if features_file.exists():
        feat_df = read_parquet(features_file)
        n_feat = len(feat_df)
        feat_span = (
            f"{feat_df['session_date'].min()} -> {feat_df['session_date'].max()}"
            if not feat_df.empty and "session_date" in feat_df.columns
            else "N/A"
        )
        n_feat_sym = (
            str(feat_df["symbol"].nunique())
            if not feat_df.empty and "symbol" in feat_df.columns
            else "0"
        )
        status_table.add_row(
            "Daily News Features",
            features_file.name,
            str(n_feat),
            feat_span,
            f"{n_feat_sym} symbols",
        )
    else:
        status_table.add_row("Daily News Features", features_file.name, "0", "N/A", "0 symbols")

    console.print()
    console.print(status_table)
    console.print()


@macro_app.command("update")
def macro_update(
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Fetch and align macro series without persisting to disk",
        ),
    ] = False,
) -> None:
    """Fetch macroeconomic indicators, align to PSX sessions, and update daily features."""
    from psx_predictor.macro.storage import MacroStorage

    console.print(
        Panel.fit(
            "[bold cyan]Macroeconomic Ingestion & Temporal Alignment (Zero Lookahead)[/bold cyan]\n"
            f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}",
            border_style="cyan",
        )
    )

    storage = MacroStorage()
    summary = storage.update(dry_run=dry_run)

    if summary.total_raw_points_collected == 0:
        console.print("[bold yellow]No macro observations collected.[/bold yellow]")
        return

    res_table = Table(title="Macroeconomic Data Ingestion Summary", box=box.ROUNDED)
    res_table.add_column("Metric", style="bold cyan")
    res_table.add_column("Value", justify="right", style="bold green")

    res_table.add_row("Raw Data Points Collected", f"{summary.total_raw_points_collected:,}")
    res_table.add_row("Indicators Updated", f"{len(summary.indicators_updated)}")
    res_table.add_row("Trading Sessions Covered", f"{summary.trading_sessions_covered:,}")
    res_table.add_row(
        "Session Date Span", f"{summary.earliest_session} -> {summary.latest_session}"
    )
    res_table.add_row("Daily Macro Feature Records", f"{summary.daily_feature_records:,}")

    console.print()
    console.print(res_table)

    # Latest indicators reading
    if summary.latest_indicators:
        ind_table = Table(title="Latest Actionable Macro Indicators", box=box.SIMPLE_HEAVY)
        ind_table.add_column("Indicator", style="bold magenta")
        ind_table.add_column("Latest Value", justify="right", style="bold cyan")

        for ind, val in summary.latest_indicators.items():
            ind_table.add_row(ind, f"{val:,.2f}")

        console.print()
        console.print(ind_table)

    console.print(
        "\n[bold green]SUCCESS: Macro update completed with zero lookahead bias![/bold green]\n"
    )


@macro_app.command("status")
def macro_status() -> None:
    """Display storage inventory of raw and processed macroeconomic indicators."""
    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    raw_file = paths["raw_macro"] / "macro_raw.parquet"
    proc_file = paths["processed_macro"] / "macro_daily.parquet"

    status_table = Table(title="Macroeconomic Storage & Indicator Inventory", box=box.ROUNDED)
    status_table.add_column("Dataset", style="bold cyan")
    status_table.add_column("Records", justify="right", style="bold green")
    status_table.add_column("Date Span", justify="center")
    status_table.add_column("Indicators / Features", justify="center")

    if raw_file.exists():
        raw_df = read_parquet(raw_file)
        n_raw = len(raw_df)
        raw_span = (
            f"{raw_df['public_release_date'].min()[:10]} -> "
            f"{raw_df['public_release_date'].max()[:10]}"
            if not raw_df.empty and "public_release_date" in raw_df.columns
            else "N/A"
        )
        n_ind = (
            str(raw_df["indicator"].nunique())
            if not raw_df.empty and "indicator" in raw_df.columns
            else "0"
        )
        status_table.add_row(
            "Raw Macro Observations",
            f"{n_raw:,}",
            raw_span,
            f"{n_ind} indicators",
        )
    else:
        status_table.add_row("Raw Macro Observations", "0", "N/A", "0 indicators")

    if proc_file.exists():
        proc_df = read_parquet(proc_file)
        n_proc = len(proc_df)
        proc_span = (
            f"{proc_df['session_date'].min()[:10]} -> {proc_df['session_date'].max()[:10]}"
            if not proc_df.empty and "session_date" in proc_df.columns
            else "N/A"
        )
        cols = [c for c in proc_df.columns if c != "session_date"]
        status_table.add_row(
            "Daily Macro Features",
            f"{n_proc:,}",
            proc_span,
            f"{len(cols)} features",
        )
    else:
        status_table.add_row("Daily Macro Features", "0", "N/A", "0 features")

    console.print()
    console.print(status_table)
    console.print()


@api_app.command("start")
def api_start(
    host: Annotated[
        str,
        typer.Option("--host", "-h", help="Host IP address to bind server"),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Port to listen on"),
    ] = 8000,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload on code changes"),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate app creation without binding port"),
    ] = False,
) -> None:
    """Start the FastAPI backend server using Uvicorn."""
    import uvicorn

    from psx_predictor.api.app import create_app

    console.print(
        f"Initializing PSX Predictor REST API on [cyan]{host}:{port}[/cyan] | "
        f"Reload: {'[green]ON[/green]' if reload else '[dim]OFF[/dim]'} | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]SERVE[/green]'}"
    )

    app_instance = create_app()

    if dry_run:
        console.print(
            f"[bold green]SUCCESS:[/bold green] FastAPI app initialized successfully with "
            f"[cyan]{len(app_instance.routes)}[/cyan] routes registered. Ready to serve!"
        )
        return

    console.print(
        f"[bold green]Swagger docs available at:[/bold green] http://{host}:{port}/docs\n"
        f"[bold green]ReDoc available at:[/bold green] http://{host}:{port}/redoc\n"
    )
    uvicorn.run(
        "psx_predictor.api.app:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
    )


@app.command("dashboard")
def dashboard_start(
    host: Annotated[
        str,
        typer.Option("--host", "-h", help="Host IP address to bind Streamlit server"),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Port to listen on"),
    ] = 8501,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Verify dashboard files and configuration without starting server",
        ),
    ] = False,
) -> None:
    """Launch the interactive Streamlit research dashboard."""
    import subprocess
    import sys

    dashboard_file = Path(__file__).parent.parent / "dashboard" / "app.py"

    if not dashboard_file.exists():
        console.print(
            f"[bold red]Error:[/bold red] Dashboard entrypoint not found at {dashboard_file}"
        )
        raise typer.Exit(code=1)

    console.print(
        f"Initializing PSX Predictor Streamlit Dashboard on [cyan]{host}:{port}[/cyan] | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]SERVE[/green]'}"
    )

    if dry_run:
        console.print(
            f"[bold green]SUCCESS:[/bold green] Dashboard entrypoint verified at "
            f"[cyan]{dashboard_file}[/cyan]. Ready to serve!"
        )
        return

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_file),
        "--server.port",
        str(port),
        "--server.address",
        host,
    ]
    console.print(f"[bold green]Starting Streamlit UI at:[/bold green] http://{host}:{port}")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        console.print("\n[yellow]Dashboard stopped by user.[/yellow]")


@schedule_app.command("run-daily")
def schedule_run_daily(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated stock symbols (e.g. 'OGDC,MEBL'). Default: all enabled.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Simulate EOD pipeline execution without network or disk side effects",
        ),
    ] = False,
    continue_on_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-error",
            help="Proceed with subsequent pipeline steps if an earlier step fails",
        ),
    ] = False,
    skip_non_trading_days: Annotated[
        bool,
        typer.Option(
            "--skip-non-trading-days",
            help=(
                "Exit without running on weekends and PSX holidays "
                "(use this when calling from Windows Task Scheduler or cron)"
            ),
        ),
    ] = False,
    catch_up: Annotated[
        bool,
        typer.Option(
            "--catch-up",
            help=(
                "Run only if today's run is due and not yet done: PSX trading day, after "
                "market close, no successful run logged today. Safe to call every hour."
            ),
        ),
    ] = False,
    step: Annotated[
        Optional[list[str]],
        typer.Option(
            "--step",
            help=(
                "Run only this step (repeatable): update_prices, collect_news, update_macro, "
                "build_features, generate_predictions, audit_predictions, "
                "paper_trading, retrain_models "
                "(retrain_models also runs by itself on the Friday run each week)"
            ),
        ),
    ] = None,
) -> None:
    """Run all steps of the daily end-of-day update now."""
    from psx_predictor.scheduler.jobs import DailyPipelineStep
    from psx_predictor.scheduler.runner import DailyPipelineRunner

    only_steps: Optional[list[DailyPipelineStep]] = None
    if step:
        valid = {s.value for s in DailyPipelineStep}
        bad = [s for s in step if s not in valid]
        if bad:
            console.print(
                f"[bold red]Unknown step(s):[/bold red] {', '.join(bad)}. "
                f"Choose from: {', '.join(sorted(valid))}"
            )
            raise typer.Exit(code=2)
        only_steps = [DailyPipelineStep(s) for s in step]

    parsed_symbols = (
        [s.strip().upper() for s in symbols.split(",") if s.strip()]
        if symbols
        else None
    )
    runner = DailyPipelineRunner(console=console)
    if catch_up:
        # The hourly task runs this. One log file of at most 2 MB, plus the three before it.
        sink = logger.add(
            runner.paths["root"] / "scheduler.log",
            rotation="2 MB",
            retention=3,
            level="INFO",
            encoding="utf-8",
        )
        try:
            caught_up = runner.run_catch_up()
        finally:
            logger.remove(sink)
        if caught_up is not None and not caught_up.success:
            raise typer.Exit(code=1)
        return
    report = runner.run_daily_pipeline(
        dry_run=dry_run,
        continue_on_error=continue_on_error,
        symbols=parsed_symbols,
        skip_non_trading_days=skip_non_trading_days,
        only_steps=only_steps,
    )
    if report is not None and not report.success:
        raise typer.Exit(code=1)


@schedule_app.command("test-alert")
def schedule_test_alert() -> None:
    """Show the alert of the daily run now, with the newest saved forecasts."""
    import datetime

    from psx_predictor.config.loader import load_config
    from psx_predictor.scheduler.jobs import PipelineRunReport
    from psx_predictor.scheduler.notify import build_alert, show
    from psx_predictor.storage.paths import get_storage_paths

    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    paths = get_storage_paths(load_config().settings.data_dir)
    alert = build_alert(PipelineRunReport(now, now, 0.0, True), paths)
    console.print(alert.text)
    shown = show(alert)
    console.print(
        "[green]Shown as a Windows notification.[/green]"
        if shown
        else "[yellow]Not shown as a notification on this computer.[/yellow]"
    )


@schedule_app.command("start")
def schedule_start(
    daemon: Annotated[
        bool,
        typer.Option("--daemon", help="Run scheduler in background non-blocking mode"),
    ] = False,
) -> None:
    """Start the long-running APScheduler process mapped to PSX operational trading sessions."""
    from psx_predictor.scheduler.runner import DailyPipelineRunner

    runner = DailyPipelineRunner(console=console)
    runner.start_daemon(blocking=not daemon)


@schedule_app.command("status")
def schedule_status() -> None:
    """Display scheduled pipeline triggers, market timings, and recent run history."""
    import json

    from psx_predictor.config.loader import load_config
    from psx_predictor.scheduler.jobs import EOD_RUN_TIME_FRI, EOD_RUN_TIME_MON_THU
    from psx_predictor.storage.paths import get_storage_paths

    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    log_file = paths["root"] / "pipeline.log"

    console.print("[bold cyan]PSX Predictor Automated Pipeline Status[/bold cyan]")
    console.print(f"Timezone: [yellow]{cfg.settings.timezone}[/yellow]")
    console.print(f"Audit Log: [yellow]{log_file}[/yellow]\n")

    # 1. Schedule Timing Table
    timing_table = Table(title="Operational Cron Trigger Schedule", box=box.ROUNDED)
    timing_table.add_column("Session Window", style="cyan")
    timing_table.add_column("Market Close", style="yellow")
    timing_table.add_column("EOD Trigger Time", style="bold green")
    timing_table.add_column("Topological Steps Executed", style="white")

    steps_desc = "Prices -> News -> Macro -> Features -> Predict -> Audit"
    mon_thu, fri = f"{EOD_RUN_TIME_MON_THU:%H:%M} PKT", f"{EOD_RUN_TIME_FRI:%H:%M} PKT"
    timing_table.add_row("Monday - Thursday", "15:30 PKT", mon_thu, steps_desc)
    timing_table.add_row("Friday", "16:30 PKT", fri, steps_desc)
    console.print(timing_table)
    console.print()

    # 2. Execution History
    if not log_file.exists():
        console.print("[dim yellow]No prior pipeline runs recorded in pipeline.log.[/dim yellow]")
        return

    runs = []
    try:
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    runs.append(json.loads(line.strip()))
    except Exception as e:
        console.print(f"[bold red]Error reading pipeline log:[/bold red] {e}")
        return

    history_table = Table(
        title=f"Recent Pipeline Execution History (Total Runs: {len(runs)})",
        box=box.ROUNDED,
    )
    history_table.add_column("Timestamp", style="cyan")
    history_table.add_column("Status", justify="center")
    history_table.add_column("Duration", justify="right", style="yellow")
    history_table.add_column("Completed Tasks", style="white")

    for run in runs[-5:]:
        status_str = (
            "[bold green]SUCCESS[/bold green]"
            if run.get("success")
            else "[bold red]FAILED[/bold red]"
        )
        dur = f"{run.get('duration_seconds', 0.0):.2f}s"
        t_count = len([t for t in run.get("tasks", []) if t.get("status") == "SUCCESS"])
        tot_t = len(run.get("tasks", []))
        history_table.add_row(
            str(run.get("started_at", ""))[:19],
            status_str,
            dur,
            f"{t_count}/{tot_t} steps",
        )

    console.print(history_table)


@health_app.command("check")
def health_check(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help="Comma-separated stock symbols to audit (e.g. 'OGDC,MEBL'). Default: all enabled.",
        ),
    ] = None,
    detailed: Annotated[
        bool,
        typer.Option("--detailed", help="Display granular per-symbol diagnostic details"),
    ] = False,
) -> None:
    """Perform end-to-end platform health inspection: data feeds, calibration, and feature drift."""
    from psx_predictor.monitoring.health import HealthStatus, SystemHealthMonitor

    parsed_symbols = (
        [s.strip().upper() for s in symbols.split(",") if s.strip()]
        if symbols
        else None
    )

    monitor = SystemHealthMonitor()
    report = monitor.run_health_check(symbols=parsed_symbols)

    # 1. Overall System Status Banner
    if report.overall_status == HealthStatus.HEALTHY:
        status_style = "bold green"
        badge = "[bold green]HEALTHY[/bold green]"
    elif report.overall_status == HealthStatus.DEGRADED:
        status_style = "bold yellow"
        badge = "[bold yellow]DEGRADED[/bold yellow]"
    else:
        status_style = "bold red"
        badge = "[bold red]CRITICAL[/bold red]"

    console.print(
        Panel(
            f"Status: {badge} | Checked at: [cyan]{report.timestamp[:19]}[/cyan]\n"
            f"Data Feed: {report.data_feed.status.value} | "
            f"Model Calibration: {report.model_audit.status.value} | "
            f"Feature Drift: {report.drift.status.value}",
            title=f"[{status_style}]PSX Predictor - System Health Audit[/{status_style}]",
            border_style=status_style.split()[-1],
        )
    )
    console.print()

    # 2. Diagnostic Summary Table
    diag_table = Table(
        title="Subsystem Health Summary",
        box=box.ROUNDED,
    )
    diag_table.add_column("Subsystem", style="cyan")
    diag_table.add_column("Status", justify="center")
    diag_table.add_column("Key Metrics / Findings", style="white")

    df_status = (
        f"[green]{report.data_feed.status.value}[/green]"
        if report.data_feed.status == HealthStatus.HEALTHY
        else f"[yellow]{report.data_feed.status.value}[/yellow]"
    )
    df_msg = (
        f"{report.data_feed.healthy_symbols}/{report.data_feed.total_symbols} active feeds ok. "
        f"Latest: {report.data_feed.latest_date or 'N/A'}"
    )
    diag_table.add_row("Data Feeds", df_status, df_msg)

    ma_status = (
        f"[green]{report.model_audit.status.value}[/green]"
        if report.model_audit.status == HealthStatus.HEALTHY
        else f"[yellow]{report.model_audit.status.value}[/yellow]"
    )
    brier_str = (
        f"{report.model_audit.brier_score:.4f}"
        if report.model_audit.brier_score is not None
        else "N/A"
    )
    ma_msg = (
        f"{report.model_audit.resolved_predictions}/{report.model_audit.total_predictions} ok | "
        f"Hit Rate: {report.model_audit.hit_rate * 100:.1f}% | Brier: {brier_str} | "
        f"Calibration: {report.model_audit.calibration_status}"
    )
    diag_table.add_row("Model Reliability", ma_status, ma_msg)

    dr_status = (
        f"[green]{report.drift.status.value}[/green]"
        if report.drift.status == HealthStatus.HEALTHY
        else f"[yellow]{report.drift.status.value}[/yellow]"
    )
    retrain_str = (
        "[bold red]YES[/bold red]"
        if report.drift.retraining_recommended
        else "[green]NO[/green]"
    )
    diag_table.add_row(
        "Distribution Drift",
        dr_status,
        f"Evaluated: {report.drift.symbols_evaluated} symbols | "
        f"Alerts: {len(report.drift.symbols_alerting)} | "
        f"Warnings: {len(report.drift.symbols_warning)} | "
        f"Not checked: {len(report.drift.symbols_not_checked)} | "
        f"Unusual market: {retrain_str}",
    )
    console.print(diag_table)
    console.print()

    # 3. Actionable Recommendations
    console.print("[bold cyan]Actionable Recommendations:[/bold cyan]")
    for r in report.recommendations:
        console.print(f"  - {r}")


@health_app.command("drift")
def health_drift(
    symbol: Annotated[
        str,
        typer.Option("--symbol", "-s", help="Stock symbol to audit (e.g. 'OGDC')"),
    ] = "OGDC",
    recent_sessions: Annotated[
        int,
        typer.Option("--recent-sessions", help="Number of trailing sessions for current window"),
    ] = 60,
    reference_sessions: Annotated[
        int,
        typer.Option("--reference-sessions", help="Number of historical sessions for baseline"),
    ] = 250,
) -> None:
    """Inspect Population Stability Index (PSI) and KS-test drift for a specific stock."""
    from psx_predictor.monitoring.drift import DriftStatus, FeatureDriftDetector

    detector = FeatureDriftDetector()
    sym = symbol.strip().upper()
    summary = detector.evaluate_symbol_drift(
        symbol=sym,
        recent_sessions=recent_sessions,
        reference_sessions=reference_sessions,
    )

    if summary.overall_status == DriftStatus.NOT_CHECKED:
        console.print(
            f"[yellow]Not checked: {summary.note} "
            f"Run 'psx features build -s {sym}' if the file is missing.[/yellow]"
        )
        return

    table_title = (
        f"Feature Distribution Drift Analysis: {sym} "
        f"(Recent {recent_sessions} vs Baseline {reference_sessions} sessions)"
    )
    table = Table(title=table_title, box=box.ROUNDED)
    table.add_column("Feature", style="bold cyan")
    table.add_column("PSI", justify="right", style="yellow")
    table.add_column("KS Stat", justify="right")
    table.add_column("KS p-value", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Recommendation", style="dim")

    for item in summary.top_drifting:
        if item.status == DriftStatus.ALERT:
            stat_str = "[bold red]ALERT[/bold red]"
        elif item.status == DriftStatus.WARNING:
            stat_str = "[bold yellow]WARNING[/bold yellow]"
        else:
            stat_str = "[green]STABLE[/green]"

        table.add_row(
            item.feature_name,
            f"{item.psi:.4f}",
            f"{item.ks_stat:.4f}",
            f"{item.ks_p_value:.4e}",
            stat_str,
            item.recommendation,
        )

    console.print(table)
    if summary.retraining_recommended:
        console.print(
            f"\n[bold red]{sym} is behaving unlike its past year: {summary.alert_features} of "
            f"{summary.total_features} indicators shifted more than ever before.[/bold red]"
        )
    else:
        console.print(
            f"\n[bold green]{sym} is within its usual range: {summary.alert_features} of "
            f"{summary.total_features} indicators shifted more than ever before.[/bold green]"
        )


def _research_store() -> "ResearchStore":
    from psx_predictor.research.store import ResearchStore

    cfg = load_config()
    return ResearchStore(storage_paths=ensure_directories(cfg.settings.data_dir))


def _fmt_score(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


@research_app.command("list")
def research_list(
    symbol: Annotated[
        Optional[str],
        typer.Option("--symbol", "-s", help="Only this symbol (e.g. OGDC)"),
    ] = None,
) -> None:
    """List research files in data/research/, newest first, with key scores."""
    store = _research_store()
    files = store.scan(symbol)
    if not files:
        console.print(
            f"[dim yellow]No research files found in {store.research_dir}.[/dim yellow]"
        )
        return

    table = Table(title=f"Research files ({store.research_dir})", box=box.ROUNDED)
    for col in ("Symbol", "Date", "Stance", "Sentiment", "Outlook 1-4w", "Risk", "Conf.", "Status"):
        table.add_column(col)
    for rf in files:
        rep = rf.report
        status = (
            "[green]OK[/green]"
            if rf.is_valid and not rf.warnings
            else ("[yellow]OK (warnings)[/yellow]" if rf.is_valid else "[red]INVALID[/red]")
        )
        table.add_row(
            rf.symbol,
            str(rf.research_date or "?"),
            (rep.recommendation.stance or "-") if rep else "-",
            _fmt_score(rep.scores.overall_sentiment) if rep else "-",
            _fmt_score(rep.scores.outlook_short_term) if rep else "-",
            _fmt_score(rep.scores.risk_score, 0) if rep else "-",
            _fmt_score(rep.scores.confidence) if rep else "-",
            status,
        )
    console.print(table)


@research_app.command("validate")
def research_validate(
    symbol: Annotated[
        Optional[str],
        typer.Option("--symbol", "-s", help="Only this symbol (e.g. OGDC)"),
    ] = None,
) -> None:
    """Check research files against the schema; exits with code 1 if any file is invalid."""
    store = _research_store()
    files = store.scan(symbol)
    if not files:
        console.print(f"[dim yellow]No research files in {store.research_dir}.[/dim yellow]")
        return

    invalid = 0
    for rf in files:
        if rf.is_valid:
            console.print(f"[green]OK[/green]      {rf.path.name}")
        else:
            invalid += 1
            console.print(f"[red]INVALID[/red] {rf.path.name}")
        for err in rf.errors:
            console.print(f"    [red]error:[/red] {err}")
        for warn in rf.warnings:
            console.print(f"    [yellow]warning:[/yellow] {warn}")
        if not rf.markdown_path.exists():
            console.print(f"    [yellow]warning:[/yellow] no matching {rf.markdown_path.name}")

    console.print(f"\n{len(files) - invalid} valid, {invalid} invalid.")
    if invalid:
        raise typer.Exit(code=1)


@research_app.command("show")
def research_show(
    symbol: Annotated[str, typer.Option("--symbol", "-s", help="PSX symbol (e.g. OGDC)")],
) -> None:
    """Show the latest valid research for a symbol."""
    store = _research_store()
    report = store.latest(symbol)
    if report is None:
        console.print(f"[dim yellow]No valid research for {symbol.upper()}.[/dim yellow]")
        raise typer.Exit(code=1)

    s = report.scores
    rec = report.recommendation
    lines = [
        f"[bold]{report.symbol}[/bold] {report.company_name or ''}",
        f"Research date: {report.research_date} (data as of {report.data_as_of or '?'})",
        f"Stance: {rec.stance or '-'}  Fair value: {_fmt_score(rec.fair_value_pkr)} PKR  "
        f"Upside: {_fmt_score(rec.upside_pct, 1)}%",
        f"Sentiment {_fmt_score(s.overall_sentiment)} | Outlook short "
        f"{_fmt_score(s.outlook_short_term)} / medium {_fmt_score(s.outlook_medium_term)} | "
        f"Risk {_fmt_score(s.risk_score, 0)} | Confidence {_fmt_score(s.confidence)}",
    ]
    if report.key_takeaways:
        lines.append("")
        lines.extend(f"- {t}" for t in report.key_takeaways)
    console.print(Panel("\n".join(lines), title="Latest research", box=box.ROUNDED))



def _request_queue() -> "RequestQueue":
    from psx_predictor.research.requests import RequestQueue

    return RequestQueue(_research_store().research_dir)


@research_app.command("requests")
def research_requests(
    show_all: Annotated[
        bool, typer.Option("--all", "-a", help="Also show done and cancelled requests")
    ] = False,
) -> None:
    """List research and video requests queued from the dashboard (open ones by default)."""
    queue = _request_queue()
    reqs = [r for r in queue.list() if show_all or r.is_open]
    if not reqs:
        console.print("[dim yellow]No open research or video requests.[/dim yellow]")
        return
    table = Table(title=f"Requests ({queue.dir})", box=box.ROUNDED)
    for col in ("Id", "Type", "Stocks", "Requested", "Status", "Note"):
        table.add_column(col)
    for r in reqs:
        table.add_row(
            r.id,
            r.label,
            ", ".join(r.symbols),
            r.created.strftime("%Y-%m-%d %H:%M"),
            r.status,
            (r.note[:60] + "...") if len(r.note) > 60 else r.note,
        )
    console.print(table)
    console.print(
        "Show a prompt with [bold]psx research request-prompt <id>[/bold]; "
        "requests close on their own when the files appear."
    )


@research_app.command("request")
def research_request_add(
    kind: Annotated[str, typer.Argument(help="research or video")],
    symbols: Annotated[str, typer.Argument(help="Comma separated symbols, e.g. OGDC,PPL")],
    note: Annotated[str, typer.Option("--note", "-n", help="Extra instructions")] = "",
    language: Annotated[
        str, typer.Option("--language", help="Video narration: English or Urdu")
    ] = "English",
    force: Annotated[
        bool, typer.Option("--force", help="Video: rebuild even if one exists")
    ] = False,
) -> None:
    """Queue a deep research or research video request (same as the dashboard page)."""
    from psx_predictor.research.requests import RequestError

    try:
        req = _request_queue().add(
            kind, symbols, note, {"language": language, "force": force}
        )
    except RequestError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Queued[/green] {req.label} for {', '.join(req.symbols)}: {req.id}")


@research_app.command("request-prompt")
def research_request_prompt(
    request_id: Annotated[str, typer.Argument(help="Request id from `psx research requests`")],
) -> None:
    """Print the ready-to-run prompt for a request."""
    from psx_predictor.research.requests import RequestError

    queue = _request_queue()
    try:
        text = queue.prompt(request_id)
    except RequestError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[dim]{queue.prompt_path(request_id)}[/dim]")
    print(text)


@research_app.command("request-status")
def research_request_status(
    request_id: Annotated[str, typer.Argument(help="Request id")],
    status: Annotated[str, typer.Argument(help="pending, in_progress, done or cancelled")],
) -> None:
    """Change a request's status (it is set to done automatically when files appear)."""
    from psx_predictor.research.requests import RequestError

    try:
        req = _request_queue().set_status(request_id, status)
    except RequestError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"{req.id}: {req.status}")


if __name__ == "__main__":
    app()


