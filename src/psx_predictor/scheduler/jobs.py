"""Pipeline step definitions, task records, and cron schedule trigger mappings."""

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from apscheduler.triggers.cron import CronTrigger


class DailyPipelineStep(str, Enum):
    """Enumeration of standard daily EOD pipeline tasks in topological order."""

    UPDATE_PRICES = "update_prices"
    COLLECT_NEWS = "collect_news"
    UPDATE_MACRO = "update_macro"
    BUILD_FEATURES = "build_features"
    GENERATE_PREDICTIONS = "generate_predictions"
    AUDIT_PREDICTIONS = "audit_predictions"
    PAPER_TRADING = "paper_trading"
    RANK_STOCKS = "rank_stocks"
    RETRAIN_MODELS = "retrain_models"  # weekly: runs only when retrain_due() says so


# The steps in plain words, for the dashboard and the daily alert.
STEP_LABELS: dict[str, str] = {
    "update_prices": "Prices",
    "collect_news": "News and announcements",
    "update_macro": "Macro (USD/PKR, Brent, KSE-100)",
    "build_features": "Features",
    "generate_predictions": "Predictions",
    "audit_predictions": "Audit of past predictions",
    "paper_trading": "Paper trading",
    "rank_stocks": "Ranking and research requests",
    "retrain_models": "Weekly model training",
}


@dataclass
class PipelineTaskResult:
    """Execution status and performance summary for an individual pipeline step."""

    step: DailyPipelineStep
    status: str  # "SUCCESS", "FAILED", "SKIPPED"
    duration_seconds: float
    message: str
    error: Optional[str] = None
    stop_run: bool = False  # later steps must not run, even with continue_on_error

    def to_dict(self) -> dict[str, Any]:
        """Convert task result to serializable dictionary."""
        return {
            "step": self.step.value,
            "status": self.status,
            "duration_seconds": round(self.duration_seconds, 2),
            "message": self.message,
            "error": self.error,
        }


@dataclass
class PipelineRunReport:
    """Consolidated end-to-end execution audit report for a daily pipeline run."""

    started_at: str
    ended_at: str
    duration_seconds: float
    success: bool
    tasks: list[PipelineTaskResult] = field(default_factory=list)
    dry_run: bool = False
    partial: bool = False  # only some steps were run (e.g. a rerun from the dashboard)

    def to_dict(self) -> dict[str, Any]:
        """Convert full run report to serializable dictionary."""
        return {
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": round(self.duration_seconds, 2),
            "success": self.success,
            "dry_run": self.dry_run,
            "partial": self.partial,
            "tasks": [t.to_dict() for t in self.tasks],
        }


# Time of day (market timezone) after which the end-of-day run may start. The market closes
# at 15:30 (16:30 on Friday), but SCS Trade publishes the day's closes about an hour later:
# from 24 Nov to 23 Dec 2026 every run at 16:00 found nothing and every run at 17:00 worked.
EOD_RUN_TIME_MON_THU = datetime.time(17, 0)
EOD_RUN_TIME_FRI = datetime.time(18, 0)

# A catch-up run retries a session at most this many times on one calendar day.
MAX_RUNS_PER_DAY = 3

# The saved models in data/models are refreshed once a week, on the Friday run.
RETRAIN_WEEKDAY = 4  # Friday


def retrain_due(today: datetime.date, last_retrain: Optional[datetime.date]) -> bool:
    """Whether the weekly model refresh should run today.

    Due when the models were never retrained by the pipeline, or when the last retrain was
    before the most recent Friday. A missed Friday (holiday, laptop off) is made up on the
    next run, and the following refresh still lands on Friday.
    """
    if last_retrain is None:
        return True
    last_friday = today - datetime.timedelta(days=(today.weekday() - RETRAIN_WEEKDAY) % 7)
    return last_retrain < last_friday


def eod_run_time(day: datetime.date) -> datetime.time:
    """Earliest time the EOD pipeline should run on a given weekday (after PSX close)."""
    return EOD_RUN_TIME_FRI if day.weekday() == 4 else EOD_RUN_TIME_MON_THU


def create_cron_triggers(timezone: str = "Asia/Karachi") -> list[CronTrigger]:
    """Construct APScheduler CronTrigger instances mapped to PSX operational sessions.

    PSX operating schedule:
      - Monday to Thursday: Market close at 15:30 PKT -> EOD batch run at 17:00 PKT.
      - Friday: Market close at 16:30 PKT -> EOD batch run at 18:00 PKT.

    Args:
        timezone: Local timezone string (default 'Asia/Karachi').

    Returns:
        List containing Mon-Thu and Friday CronTrigger instances.
    """
    mon_thu_trigger = CronTrigger(
        day_of_week="mon-thu",
        hour=EOD_RUN_TIME_MON_THU.hour,
        minute=EOD_RUN_TIME_MON_THU.minute,
        timezone=timezone,
    )
    fri_trigger = CronTrigger(
        day_of_week="fri",
        hour=EOD_RUN_TIME_FRI.hour,
        minute=EOD_RUN_TIME_FRI.minute,
        timezone=timezone,
    )
    return [mon_thu_trigger, fri_trigger]
