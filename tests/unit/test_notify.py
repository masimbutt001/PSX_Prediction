"""The daily alert: what it says and how it reaches Windows."""

import base64
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import pytest
from loguru import logger
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.companies.events import PAYOUT_COLUMNS, SEEN, payouts_file
from psx_predictor.scheduler import notify
from psx_predictor.scheduler.jobs import DailyPipelineStep, PipelineRunReport, PipelineTaskResult
from psx_predictor.scheduler.runner import DailyPipelineRunner
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories


def _predictions() -> pd.DataFrame:
    rows = []
    for i in range(9):
        up = 0.62 - 0.03 * i
        signal = "BUY" if up >= 0.52 else "SELL" if up <= 0.48 else "HOLD"
        for day, made, outcome in (
            ("2026-12-23", "2026-12-22T13:00:00+00:00", 0.01),
            ("2026-12-24", "2026-12-23T13:00:00+00:00", None),
        ):
            rows.append(
                {
                    "prediction_id": f"{i}{day}",
                    "symbol": f"S{i}",
                    "generated_at": made,
                    "target_date": day,
                    "up_probability": up,
                    "signal": signal,
                    "realized_outcome": outcome,
                    "is_correct": None if outcome is None else signal == "BUY",
                }
            )
    return pd.DataFrame(rows)


def _report(*failed: DailyPipelineStep) -> PipelineRunReport:
    tasks = [
        PipelineTaskResult(
            s,
            "FAILED" if s in failed else "SUCCESS",
            1.0,
            "SCS did not answer <timeout>" if s in failed else "ok",
        )
        for s in DailyPipelineStep
    ]
    return PipelineRunReport("a", "b", 1.0, not failed, tasks)


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    p = ensure_directories(tmp_path)
    write_parquet_atomic(_predictions(), p["predictions"] / "predictions.parquet")
    return p


def test_good_run_lists_the_new_calls_and_the_last_result(paths: dict[str, Path]) -> None:
    alert = notify.build_alert(_report(), paths, ["The KMI-30 list changed."])
    assert alert.ok
    assert alert.title == "PSX forecast for Thursday 24 December"
    assert alert.lines[0] == "4 BUY, 4 SELL, 1 HOLD"
    assert alert.lines[1].startswith("Highest chance of a rise: S0 62%, S1 59%, S2 56%.")
    assert "Lowest: S8 38%" in alert.lines[1]
    assert alert.lines[2] == "Wed 23 Dec: 4 of 8 BUY and SELL calls were right."
    assert alert.lines[3] == "Check: The KMI-30 list changed."


def test_alert_names_a_dividend_on_the_next_session(paths: dict[str, Path]) -> None:
    row = ["OGDC", "OGDC", "2026-12-24", 50.0, None, None, "2026-12-23", "2026-12-23"]
    write_parquet_atomic(pd.DataFrame([row], columns=[*PAYOUT_COLUMNS, *SEEN]), payouts_file(paths))
    alert = notify.build_alert(_report(), paths)
    assert alert.lines[1] == "On this day: OGDC: Dividend 50% of the face value."
    assert alert.lines[2].startswith("Highest chance of a rise")


def test_failed_run_says_what_broke_and_what_happens_next(paths: dict[str, Path]) -> None:
    alert = notify.build_alert(_report(DailyPipelineStep.COLLECT_NEWS), paths)
    assert not alert.ok
    assert alert.title == "PSX daily run: problem with News and announcements"
    assert "forecasts were still made" in alert.text
    prices = notify.build_alert(
        _report(DailyPipelineStep.UPDATE_PRICES, DailyPipelineStep.GENERATE_PREDICTIONS), paths
    )
    assert "No new forecasts were made" in prices.text


def test_toast_is_valid_xml_and_opens_the_dashboard(paths: dict[str, Path]) -> None:
    alert = notify.build_alert(_report(DailyPipelineStep.UPDATE_PRICES), paths)
    root = ElementTree.fromstring(notify.toast_xml(alert))
    assert root.get("launch") == notify.DASHBOARD_URL
    texts = [t.text for t in root.iter("text")]
    assert texts[0] == alert.title
    assert "<timeout>" in (texts[1] or "")
    command = notify.toast_command(alert)
    script = base64.b64decode(command[-1]).decode("utf-16-le")
    assert command[0] == "powershell.exe" and "ToastNotificationManager" in script
    assert "{xml}" not in script and "{app}" not in script


def test_full_runs_leave_a_summary_and_partial_runs_do_not(tmp_path: Path) -> None:
    runner = DailyPipelineRunner(data_dir=tmp_path / "data")
    summary = runner.paths["reports"] / notify.SUMMARY_FILE
    runner.run_step = lambda step, dry_run=False: PipelineTaskResult(step, "SUCCESS", 0.0, "ok")  # type: ignore[method-assign]
    runner.run_daily_pipeline(dry_run=True)
    runner.run_daily_pipeline(only_steps=[DailyPipelineStep.UPDATE_MACRO])
    assert not summary.exists()
    runner.run_daily_pipeline()
    assert summary.read_text(encoding="utf-8").startswith("PSX daily run finished")


def test_nothing_is_shown_when_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notify.sys, "platform", "win32")
    called = []
    monkeypatch.setattr(notify.subprocess, "run", lambda *a, **k: called.append(a))
    assert notify.show(notify.Alert("t", [], True)) is False
    assert called == []


def test_hourly_check_writes_its_own_log_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PSX_DATA_DIR", str(tmp_path / "data"))

    def fake(self: DailyPipelineRunner, now: object = None) -> None:
        logger.info("nothing to do yet")

    monkeypatch.setattr(DailyPipelineRunner, "run_catch_up", fake)
    result = CliRunner().invoke(app, ["schedule", "run-daily", "--catch-up"])
    assert result.exit_code == 0
    log = (tmp_path / "data" / "scheduler.log").read_text(encoding="utf-8")
    assert "nothing to do yet" in log
