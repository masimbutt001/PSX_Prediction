"""`psx paper ...`: every strategy with pretend money, from today on."""

from __future__ import annotations

import typer

from psx_predictor.cli.quant import _num, _pct, _setup, _table, console

paper_app = typer.Typer(
    help="Paper trading: follow every strategy with pretend money", no_args_is_help=True
)


@paper_app.command("update")
def update_cmd() -> None:
    """Note what each account wants next and update the results (the daily run does this)."""
    from psx_predictor.paper.accounts import update_paper

    _, paths, symbols = _setup(None, True)
    with console.status("Working out what each account wants...") as status:
        done = update_paper(
            paths, symbols, progress=lambda day: status.update(f"Deciding after {day}...")
        )
    console.print(done.note)
    if not done.decisions.empty:
        show_cmd()


@paper_app.command("show")
def show_cmd() -> None:
    """Results of every paper account so far."""
    from psx_predictor.paper.accounts import START_CASH, load_replay, summarize, verdict

    _, paths, _ = _setup(None, True)
    result = load_replay(paths)
    table = summarize(result)
    if table.empty:
        console.print("No paper accounts yet. They start with the next daily run.")
        return
    out = _table(
        f"Paper accounts, PKR {START_CASH:,.0f} each since {table['since'].min()}",
        ["Account", "Value", "Result", "Lead", "Largest fall", "Invested", "Trades", "Costs"],
    )
    out.add_column("So far", justify="left")
    for _, r in table.iterrows():
        out.add_row(
            r["account"],
            _num(r["value"], ",.0f"),
            _pct(r["gain"], signed=True),
            _pct(r["vs_hold"], signed=True),
            _pct(r["max_fall"]),
            _pct(r["avg_invested"]),
            str(r["trades"]),
            _num(r["costs"], ",.0f"),
            verdict(r),
        )
    console.print(out)
