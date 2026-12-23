"""`psx storage ...`: data folders and DuckDB views."""

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich import box
from rich.table import Table

from psx_predictor.cli.common import console
from psx_predictor.config.loader import load_config
from psx_predictor.storage.duckdb_client import DuckDBClient
from psx_predictor.storage.paths import ensure_directories, get_storage_paths

storage_app = typer.Typer(help="Manage and inspect local analytical storage & DuckDB")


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
