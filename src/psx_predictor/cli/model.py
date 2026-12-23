"""`psx model ...`: train, compare and test models."""

from typing import Annotated

import typer

from psx_predictor.cli.common import console
from psx_predictor.cli.shared_model import shared_test_cmd, shared_train_cmd

model_app = typer.Typer(help="Train, evaluate, and benchmark predictive models")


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
