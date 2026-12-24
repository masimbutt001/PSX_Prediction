"""`psx research ...`: research files and requests."""

import datetime
from typing import TYPE_CHECKING, Annotated, Optional

import typer
from rich import box
from rich.panel import Panel
from rich.table import Table

from psx_predictor.cli.common import console
from psx_predictor.config.loader import load_config
from psx_predictor.storage.paths import ensure_directories

if TYPE_CHECKING:
    from psx_predictor.research.requests import RequestQueue
    from psx_predictor.research.store import ResearchStore

research_app = typer.Typer(help="List, validate, and inspect stock research files")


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
    """Check research files against the schema and PSX; exits with code 1 if any is invalid."""
    from psx_predictor.news.calendar import PKT_TZ
    from psx_predictor.research.checks import all_warnings
    from psx_predictor.research.facts import load_facts

    paths = ensure_directories(load_config().settings.data_dir)
    store = _research_store()
    files = store.scan(symbol)
    if not files:
        console.print(f"[dim yellow]No research files in {store.research_dir}.[/dim yellow]")
        return

    invalid = 0
    # The checks against PSX only make sense for the newest file of a stock.
    facts = load_facts(paths, datetime.datetime.now(PKT_TZ).date())
    reports = {rf.path: rf.report for rf in files if rf.report is not None}
    checked: set[str] = set()
    for rf in files:
        if rf.is_valid:
            console.print(f"[green]OK[/green]      {rf.path.name}")
        else:
            invalid += 1
            console.print(f"[red]INVALID[/red] {rf.path.name}")
        for err in rf.errors:
            console.print(f"    [red]error:[/red] {err}")
        warnings = list(rf.warnings)
        if rf.is_valid and rf.report is not None:
            same_stock = [r for r in reports.values() if r.symbol == rf.report.symbol]
            known = None if rf.symbol in checked else facts.get(rf.symbol)
            checked.add(rf.symbol)
            warnings += all_warnings(rf.report, same_stock, known, rf.read_markdown() or "")
        for warn in warnings:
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


@research_app.command("rank")
def research_rank() -> None:
    """Rate all followed stocks against each other by fixed rules."""
    from psx_predictor.news.calendar import PKT_TZ
    from psx_predictor.research.facts import load_facts
    from psx_predictor.research.ranking import rate

    paths = ensure_directories(load_config().settings.data_dir)
    ranked = rate(load_facts(paths, datetime.datetime.now(PKT_TZ).date()).values())
    if ranked.empty:
        console.print("[dim yellow]There are not enough company figures yet.[/dim yellow]")
        return
    names = ("Rank", "Stock", "Rating", "Score", "Value", "Quality", "Growth", "Momentum")
    table = Table(title=f"Ranking on {ranked['date'].iloc[0]}", box=box.ROUNDED)
    for col in (*names, "Price", "Fair value (low / middle / high)"):
        table.add_column(col)
    for r in ranked.astype(object).where(ranked.notna(), None).itertuples(index=False):
        fair = " / ".join(_fmt_score(v, 0) for v in (r.low, r.middle, r.high))
        scores = (_fmt_score(v, 0) for v in (r.score, r.value, r.quality, r.growth, r.momentum))
        table.add_row(str(r.rank), r.symbol, r.rating, *scores, f"{r.price:,.2f}", fair)
    console.print(table)
    console.print("This puts facts in order. It is not a forecast.")


@research_app.command("due")
def research_due_list() -> None:
    """List the stocks that need new research, and why."""
    from psx_predictor.companies.notices import load_notices
    from psx_predictor.news.calendar import PKT_TZ
    from psx_predictor.research.due import research_due
    from psx_predictor.research.facts import load_facts

    config = load_config()
    paths = ensure_directories(config.settings.data_dir)
    today = datetime.datetime.now(PKT_TZ).date()
    symbols = [s.symbol for s in config.get_enabled_stocks()]
    files = _research_store().scan()
    facts = load_facts(paths, today, symbols, files)
    due = research_due(symbols, files, load_notices(paths), facts, today)
    for item in due:
        console.print(f"[bold]{item.symbol}[/bold] {item.reason}")
    console.print(f"{len(due)} of {len(symbols)} stocks need new research.")


@research_app.command("fix-links")
def research_fix_links() -> None:
    """Look up the real pages behind temporary Google links in the sources."""
    from psx_predictor.research.links import resolve_links

    done = resolve_links(_research_store().research_dir)
    console.print(
        f"{done.found} links now lead to the page itself, {done.gone} had already stopped "
        f"working, {done.left} are left for the next run."
    )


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
    from psx_predictor.news.calendar import PKT_TZ
    from psx_predictor.research.facts import load_facts, official_numbers
    from psx_predictor.research.requests import RequestError, normalize_symbols

    paths = ensure_directories(load_config().settings.data_dir)
    today = datetime.datetime.now(PKT_TZ).date()
    try:
        facts = load_facts(paths, today, normalize_symbols(symbols))
        numbers = official_numbers(facts.values())
        options = {"language": language, "force": force}
        req = _request_queue().add(kind, symbols, note, options, numbers)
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
