"""`psx calendar ...`: coming dividends and meetings, and the newest company results."""

from __future__ import annotations

import datetime

import typer

from psx_predictor.cli.quant import _num, _pct, _setup, _table, console

calendar_app = typer.Typer(
    help="Coming dividends and meetings, and the newest company results", no_args_is_help=True
)


@calendar_app.command("update")
def update_cmd() -> None:
    """Read the dividend, meeting and results lists again (the daily run does this)."""
    from psx_predictor.companies.events import update_events
    from psx_predictor.companies.group import update_announced

    _, paths, _ = _setup(None, True)
    done = update_events(paths)
    console.print(f"Saved {done['payouts']} payouts and {done['meetings']} meetings.")
    console.print(f"{update_announced(paths)} new numbers from PSX's results list.")
    show_cmd()


@calendar_app.command("show")
def show_cmd() -> None:
    """What is coming for the followed stocks, and what they reported last."""
    from psx_predictor.companies.events import coming_up
    from psx_predictor.companies.figures import load_figures
    from psx_predictor.companies.group import load_group
    from psx_predictor.companies.notices import load_notices
    from psx_predictor.companies.results import results_table
    from psx_predictor.news.calendar import PKT_TZ
    from psx_predictor.portfolio.holdings import held_symbols

    _, paths, symbols = _setup(None, True)
    symbols = sorted({*symbols, *held_symbols(paths)})
    today = datetime.datetime.now(PKT_TZ).date()
    notices = load_notices(paths)

    coming = coming_up(paths, symbols, today, notices)
    if coming.empty:
        console.print("Nothing is listed for these stocks in the next 60 days.")
    else:
        out = _table("Coming up", ["Date", "Stock"])
        out.add_column("What", justify="left")
        out.add_column("Details", justify="left")
        for e in coming.itertuples(index=False):
            out.add_row(e.date, e.symbol, e.what, e.note)
        console.print(out)

    figures = load_figures(paths)
    results = results_table(figures, notices, today, symbols, load_group(paths, figures))
    if results.empty:
        console.print("No company figures yet. The next daily run reads them.")
        return
    out = _table(
        "Newest results, earnings per share",
        ["Stock", "Announced", "Period to", "Accounts", "Rs", "Year before", "Change", "Sales"],
    )
    for r in results.itertuples(index=False):
        out.add_row(
            r.symbol,
            str(r.announced or "-"),
            str(r.period_end),
            r.accounts,
            _num(r.eps, ".2f"),
            _num(r.eps_before, ".2f"),
            r.change,
            _pct(r.sales_change, signed=True),
        )
    console.print(out)
