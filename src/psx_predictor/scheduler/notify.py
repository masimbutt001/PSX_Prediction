"""Tell the user how the daily run went, with a Windows notification.

The run happens in the background, so without this a failed day goes unnoticed until someone
opens the dashboard. The same text is saved to data/reports/daily_summary.txt. Nothing is sent
over the internet: the notification is shown by Windows itself, and a click on it opens the
dashboard on this computer.
"""

from __future__ import annotations

import base64
import datetime
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

import pandas as pd
from loguru import logger

from psx_predictor.predictions.track_record import fair_calls, scored_calls
from psx_predictor.scheduler.jobs import STEP_LABELS, PipelineRunReport
from psx_predictor.storage.parquet_io import read_parquet

DASHBOARD_URL = "http://127.0.0.1:8501"
SUMMARY_FILE = "daily_summary.txt"
# Windows shows notifications only for programs it knows; Windows PowerShell is on every PC.
_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
_TOAST_SCRIPT = """
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument,Windows.Data.Xml.Dom.XmlDocument,ContentType=WindowsRuntime] | Out-Null
$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{xml}'))
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml($text)
$toast = New-Object Windows.UI.Notifications.ToastNotification $xml
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{app}').Show($toast)
"""  # noqa: E501
TOP_NAMES = 3


@dataclass(frozen=True)
class Alert:
    """A short message about one daily run."""

    title: str
    lines: list[str]
    ok: bool

    @property
    def text(self) -> str:
        return "\n".join([self.title, *self.lines])


def _names(rows: pd.DataFrame) -> str:
    return ", ".join(
        f"{r.symbol} {float(r.up_probability):.0%}" for r in rows.itertuples(index=False)
    )


def forecast_lines(predictions: pd.DataFrame) -> tuple[Optional[datetime.date], list[str]]:
    """The newest session's calls in two lines, and last session's result in one."""
    if predictions.empty:
        return None, []
    calls = fair_calls(predictions)
    day = str(calls["target_date"].max())
    now = calls[calls["target_date"] == day].sort_values("up_probability", ascending=False)
    counts = now["signal"].value_counts()
    lines = [", ".join(f"{int(counts.get(s, 0))} {s}" for s in ("BUY", "SELL", "HOLD"))]
    if len(now) > 2 * TOP_NAMES:
        lines.append(
            f"Highest chance of a rise: {_names(now.head(TOP_NAMES))}. "
            f"Lowest: {_names(now.tail(TOP_NAMES).iloc[::-1])}."
        )
    scored = scored_calls(predictions)
    if not scored.empty:
        last = scored[scored["target_date"] == scored["target_date"].max()]
        made = last[last["signal"].isin(["BUY", "SELL"])]
        if len(made):
            when = datetime.date.fromisoformat(str(made["target_date"].iloc[0]))
            lines.append(
                f"{when:%a} {when.day} {when:%b}: {int(made['is_correct'].sum())} of "
                f"{len(made)} BUY and SELL calls were right."
            )
    return datetime.date.fromisoformat(day), lines


def event_line(paths: dict[str, Path], day: datetime.date) -> Optional[str]:
    """Dividends and results of followed or owned stocks on the session being forecast."""
    from psx_predictor.companies.events import coming_up
    from psx_predictor.companies.notices import load_notices
    from psx_predictor.config.loader import load_config
    from psx_predictor.portfolio.holdings import held_symbols

    stocks = {s.symbol for s in load_config().get_enabled_stocks()} | set(held_symbols(paths))
    events = coming_up(paths, stocks, day, load_notices(paths), days=0)
    events = events[events["kind"] != "meeting"]
    if events.empty:
        return None
    named = "; ".join(f"{e.symbol}: {e.what}" for e in events.head(4).itertuples(index=False))
    return f"On this day: {named}." + (f" And {len(events) - 4} more." if len(events) > 4 else "")


def research_line(paths: dict[str, Path]) -> Optional[str]:
    """The stocks that wait for new research."""
    from psx_predictor.research.requests import RequestQueue

    waiting = sorted(
        {
            symbol
            for request in RequestQueue(paths["root"] / "research").list()
            if request.is_open and request.kind == "research"
            for symbol in request.symbols
        }
    )
    if not waiting:
        return None
    named = ", ".join(waiting[:6]) + (f" and {len(waiting) - 6} more" if len(waiting) > 6 else "")
    return f'New research needed: {named}. Say "do my research requests" to Claude.'


def build_alert(
    report: PipelineRunReport, paths: dict[str, Path], warnings: Optional[list[str]] = None
) -> Alert:
    """The message for a finished run: the new forecast, or what went wrong."""
    failed = [t for t in report.tasks if t.status == "FAILED"]
    file = paths["predictions"] / "predictions.parquet"
    try:
        day, lines = forecast_lines(read_parquet(file) if file.exists() else pd.DataFrame())
    except Exception as exc:  # the message must go out even with a damaged file
        logger.warning(f"Could not read the forecasts for the alert: {exc}")
        day, lines = None, []

    if day is not None:
        try:
            event = event_line(paths, day)
            if event:
                lines.insert(1, event)
        except Exception as exc:
            logger.warning(f"Could not read the calendar for the alert: {exc}")

    try:
        research = research_line(paths)
        if research:
            lines.append(research)
    except Exception as exc:
        logger.warning(f"Could not read the research requests for the alert: {exc}")

    checks = [f"Check: {w}" for w in warnings or []]
    if failed:
        names = ", ".join(STEP_LABELS.get(t.step.value, t.step.value) for t in failed)
        first = failed[0].message.strip().splitlines()[0][:160] if failed[0].message else ""
        made = any(
            t.step.value == "generate_predictions" and t.status == "SUCCESS" for t in report.tasks
        )
        after = (
            "The new forecasts were still made." if made else "No new forecasts were made."
        ) + " The hourly check tries again, up to three times a day."
        return Alert(
            f"PSX daily run: problem with {names}", [x for x in (first, after) if x] + checks, False
        )
    title = "PSX daily run finished"
    if day is not None:
        title = f"PSX forecast for {day:%A} {day.day} {day:%B}"
    return Alert(title, lines + checks, True)


def toast_xml(alert: Alert, url: str = DASHBOARD_URL) -> str:
    """Windows toast with a title and up to two text blocks; a click opens the dashboard."""
    body = [alert.title, "\n".join(alert.lines[:1]), "\n".join(alert.lines[1:3])]
    texts = "".join(f"<text>{escape(t)}</text>" for t in body if t)
    return (
        f'<toast activationType="protocol" launch="{escape(url)}"><visual>'
        f'<binding template="ToastGeneric">{texts}</binding></visual></toast>'
    )


def toast_command(alert: Alert) -> list[str]:
    """The Windows PowerShell call that shows the alert."""
    xml = base64.b64encode(toast_xml(alert).encode("utf-8")).decode("ascii")
    script = _TOAST_SCRIPT.replace("{xml}", xml).replace("{app}", _APP_ID)
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]


def show(alert: Alert) -> bool:
    """Show the alert on Windows. Returns whether it was shown; never raises."""
    if os.environ.get("PSX_NOTIFY", "1") == "0" or sys.platform != "win32":
        return False
    try:
        done = subprocess.run(  # noqa: S603
            toast_command(alert),
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"Could not show the Windows notification: {exc}")
        return False
    if done.returncode != 0:
        logger.warning(f"Windows did not show the notification: {done.stderr.strip()[:300]}")
        return False
    return True


def notify_run(
    report: PipelineRunReport, paths: dict[str, Path], warnings: Optional[list[str]] = None
) -> Alert:
    """Save and show the message for a finished run."""
    alert = build_alert(report, paths, warnings)
    folder = paths["reports"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SUMMARY_FILE).write_text(alert.text + "\n", encoding="utf-8")
    show(alert)
    return alert
