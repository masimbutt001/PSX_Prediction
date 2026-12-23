"""Main entrypoint for the PSX Predictor CLI: every command group, one module each."""

import typer

from psx_predictor import __version__
from psx_predictor.cli.backtest import backtest_command
from psx_predictor.cli.calendar import calendar_app
from psx_predictor.cli.common import console
from psx_predictor.cli.config import config_app
from psx_predictor.cli.data import data_app
from psx_predictor.cli.features import features_app
from psx_predictor.cli.flows import flows_app
from psx_predictor.cli.health import health_app
from psx_predictor.cli.macro import macro_app
from psx_predictor.cli.model import model_app
from psx_predictor.cli.news import news_app
from psx_predictor.cli.paper import paper_app
from psx_predictor.cli.predict import predict_app
from psx_predictor.cli.quant import quant_app
from psx_predictor.cli.research import research_app
from psx_predictor.cli.schedule import schedule_app
from psx_predictor.cli.serve import api_app, dashboard_start
from psx_predictor.cli.smart_money import smart_money_app
from psx_predictor.cli.storage import storage_app

app = typer.Typer(
    name="psx",
    help="Pakistan Stock Exchange (PSX) Prediction and Analytics Platform CLI",
    add_completion=False,
    no_args_is_help=True,
)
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
app.add_typer(calendar_app, name="calendar")


@app.command()
def version() -> None:
    """Show the currently installed PSX Predictor version."""
    console.print(f"[bold green]PSX Predictor[/bold green] version [cyan]{__version__}[/cyan]")


app.command("backtest")(backtest_command)
app.command("dashboard")(dashboard_start)


if __name__ == "__main__":
    app()
