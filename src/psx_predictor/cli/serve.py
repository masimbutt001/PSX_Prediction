"""`psx api ...` and `psx dashboard`: start the local servers."""

from pathlib import Path
from typing import Annotated

import typer

from psx_predictor.cli.common import console

api_app = typer.Typer(help="Manage and serve the REST API")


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
