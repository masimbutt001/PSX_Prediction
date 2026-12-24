"""`psx schedule ...`: the daily run and its alert."""

import datetime
import json
from typing import Annotated, Optional

import typer
from loguru import logger
from rich import box
from rich.table import Table

from psx_predictor.cli.common import console
from psx_predictor.config.loader import load_config
from psx_predictor.storage.paths import get_storage_paths

schedule_app = typer.Typer(help="Manage automated daily pipeline schedules")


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
                "paper_trading, rank_stocks, retrain_models "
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
        [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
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

    from psx_predictor.scheduler.jobs import PipelineRunReport
    from psx_predictor.scheduler.notify import build_alert, show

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


def _pkt(started_at: object) -> str:
    """The start of a run in Pakistan time; the log keeps UTC."""
    from psx_predictor.news.calendar import PKT_TZ

    try:
        started = datetime.datetime.fromisoformat(str(started_at))
    except ValueError:
        return str(started_at or "")[:19]
    if started.tzinfo is None:
        started = started.replace(tzinfo=datetime.timezone.utc)
    return f"{started.astimezone(PKT_TZ):%Y-%m-%d %H:%M}"


@schedule_app.command("status")
def schedule_status() -> None:
    """Display scheduled pipeline triggers, market timings, and recent run history."""

    from psx_predictor.scheduler.jobs import EOD_RUN_TIME_FRI, EOD_RUN_TIME_MON_THU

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

    steps_desc = "Prices -> News -> Macro -> Features -> Predict -> Audit -> Paper trading"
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
    history_table.add_column("Started (PKT)", style="cyan")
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
            _pkt(run.get("started_at")),
            status_str,
            dur,
            f"{t_count}/{tot_t} steps",
        )

    console.print(history_table)
