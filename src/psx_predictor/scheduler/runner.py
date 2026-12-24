"""Daily EOD pipeline orchestrator and daemon runner."""

import datetime
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.schedulers.blocking import BlockingScheduler
from loguru import logger
from rich import box
from rich.console import Console
from rich.table import Table

from psx_predictor.config.loader import load_config
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.scheduler.jobs import (
    EOD_RUN_TIME_FRI,
    EOD_RUN_TIME_MON_THU,
    MAX_RUNS_PER_DAY,
    STEP_LABELS,
    DailyPipelineStep,
    PipelineRunReport,
    PipelineTaskResult,
    create_cron_triggers,
    eod_run_time,
    retrain_due,
)
from psx_predictor.storage.paths import ensure_directories


class PricesNotPublishedError(RuntimeError):
    """The newest session's closing prices are not out yet; the run should be tried later."""


class DailyPipelineRunner:
    """Orchestrates end-to-end daily operational routine for the PSX Predictor platform."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        config_dir: Optional[Path] = None,
        log_path: Optional[Path] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        console: Optional[Console] = None,
    ) -> None:
        self.config = load_config(config_dir)
        target_dir = data_dir or self.config.settings.data_dir
        self.paths = ensure_directories(target_dir)
        self.log_file = log_path or (self.paths["root"] / "pipeline.log")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.console = console or Console()
        self._target_symbols: Optional[list[str]] = None

    def _execute_with_retry(
        self,
        action: Callable[[], Any],
        step_name: str,
        max_retries: Optional[int] = None,
        initial_delay: Optional[float] = None,
    ) -> Any:
        """Execute callable with exponential backoff on transient errors."""
        retries = max_retries if max_retries is not None else self.max_retries
        delay = initial_delay if initial_delay is not None else self.retry_delay
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                return action()
            except Exception as exc:
                last_exc = exc
                wait_time = delay * (2**attempt)
                logger.warning(
                    f"Step '{step_name}' failed attempt {attempt + 1}/{retries}: {exc}. "
                    f"Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)

        if last_exc:
            raise last_exc
        raise RuntimeError(f"Step '{step_name}' failed after {retries} attempts.")

    def run_step(self, step: DailyPipelineStep, dry_run: bool = False) -> PipelineTaskResult:
        """Execute a single pipeline step in topological order."""
        t0 = time.perf_counter()
        logger.info(f"Executing pipeline step: {step.value} (dry_run={dry_run})")

        try:
            if step == DailyPipelineStep.UPDATE_PRICES:
                msg = self._step_update_prices(dry_run=dry_run)
            elif step == DailyPipelineStep.COLLECT_NEWS:
                msg = self._step_collect_news(dry_run=dry_run)
            elif step == DailyPipelineStep.UPDATE_MACRO:
                msg = self._step_update_macro(dry_run=dry_run)
            elif step == DailyPipelineStep.BUILD_FEATURES:
                msg = self._step_build_features(dry_run=dry_run)
            elif step == DailyPipelineStep.GENERATE_PREDICTIONS:
                msg = self._step_generate_predictions(dry_run=dry_run)
            elif step == DailyPipelineStep.AUDIT_PREDICTIONS:
                msg = self._step_audit_predictions(dry_run=dry_run)
            elif step == DailyPipelineStep.PAPER_TRADING:
                msg = self._step_paper_trading(dry_run=dry_run)
            elif step == DailyPipelineStep.RANK_STOCKS:
                msg = self._step_rank_stocks(dry_run=dry_run)
            elif step == DailyPipelineStep.RETRAIN_MODELS:
                msg = self._step_retrain_models(dry_run=dry_run)
            else:
                raise ValueError(f"Unknown pipeline step: {step}")

            duration = time.perf_counter() - t0
            return PipelineTaskResult(
                step=step,
                status="SUCCESS",
                duration_seconds=duration,
                message=msg,
            )

        except Exception as exc:
            duration = time.perf_counter() - t0
            err_msg = str(exc)
            logger.error(f"Error in step '{step.value}': {err_msg}")
            return PipelineTaskResult(
                step=step,
                status="FAILED",
                duration_seconds=duration,
                message=f"Step execution failed: {err_msg}",
                error=err_msg,
                stop_run=isinstance(exc, PricesNotPublishedError),
            )

    def _refresh_corporate_actions(self, symbols: list[str], max_age_days: float = 7.0) -> str:
        """Re-fetch split, bonus and dividend history from Yahoo about once a week.

        Best effort: a failure only logs a warning and the saved table stays in use.
        """
        from psx_predictor.processing.known_actions import (
            actions_age_days,
            fetch_yahoo_actions,
            save_actions,
        )

        data_dir = self.paths["root"]
        age = actions_age_days(data_dir)
        if age is not None and age < max_age_days:
            return ""
        try:
            table, missing = fetch_yahoo_actions(symbols)
            if table.empty:
                logger.warning("Yahoo returned no corporate actions; keeping the saved table.")
                return ""
            covered = sorted(set(table["symbol"]))
            save_actions(table, data_dir, replace_symbols=covered)
            note = f"corporate actions refreshed for {len(covered)} stocks"
            if missing:
                note += f" (none on Yahoo for {', '.join(missing)})"
            return note
        except Exception as exc:
            logger.warning(f"Corporate actions refresh skipped: {exc}")
            return ""

    def _refresh_kmi30_list(self, max_age_days: int = 7, max_files: int = 10) -> None:
        """Read the newest KMI-30 list about once a week and find the day of any change.

        Best effort, and only once the past lists are loaded (`psx data kmi30`).
        """
        from psx_predictor.collectors.kmi30_members import KMI30Members

        try:
            members = KMI30Members(self.paths)
            age = members.age_days(self._local_today())
            if age is not None and age >= max_age_days:
                members.update(max_files=max_files)
        except Exception as exc:
            logger.warning(f"KMI-30 list refresh skipped: {exc}")

    def _step_update_prices(self, dry_run: bool) -> str:
        """Step 1: Fetch today's closing prices for all enabled stocks."""
        symbols = self._target_symbols or [s.symbol for s in self.config.get_enabled_stocks()]
        if dry_run:
            return f"[DRY-RUN] Simulated price update for {len(symbols)} enabled stocks"

        from psx_predictor.processing.updater import IncrementalUpdater, last_completed_session

        # Default collector is CompositeCollector (SCSTrade, then Yahoo)
        updater = IncrementalUpdater(storage_paths=self.paths)
        session = last_completed_session(self._local_today(), now=updater._now())
        if not updater.session_published(symbols, session):
            raise PricesNotPublishedError(
                f"Closing prices for {session.isoformat()} are not published yet."
            )
        self._refresh_kmi30_list()
        if self._target_symbols is None:
            symbols = [*symbols, *self._extra_price_symbols(symbols)]
        actions_note = self._refresh_corporate_actions(symbols)
        res = self._execute_with_retry(
            lambda: updater.update_universe(symbols=symbols),
            step_name="update_prices",
        )
        succeeded = res.updated_symbols + res.up_to_date_symbols + res.bootstrapped_symbols
        if res.failed_symbols and succeeded == 0:
            raise RuntimeError(
                f"Price update failed for all {res.total_symbols} symbols; "
                "no new market data was collected."
            )
        msg = (
            f"Updated {succeeded}/{res.total_symbols} stock price series "
            f"(+{res.total_records_added} rows)"
        )
        if actions_note:
            msg += f"; {actions_note}"
        if res.failed_symbols:
            failed = sorted(
                s for s, r in res.symbol_results.items() if getattr(r, "status", "") == "FAILED"
            )
            msg += f"; {res.failed_symbols} failed: {', '.join(failed) or 'see log'}"
        return msg

    def _step_collect_news(self, dry_run: bool) -> str:
        """Step 2: Collect latest financial news & corporate announcements and score sentiment."""
        if dry_run:
            return "[DRY-RUN] Simulated news collection and sentiment scoring"

        from psx_predictor.companies.events import update_events
        from psx_predictor.companies.group import update_announced
        from psx_predictor.news.dps_announcements import DPSAnnouncementsCollector
        from psx_predictor.news.processor import NewsNLPProcessor
        from psx_predictor.news.rss_collector import RSSNewsCollector

        symbols = self._target_symbols or [s.symbol for s in self.config.get_enabled_stocks()]
        if not self._target_symbols:
            symbols = [*symbols, *self._extra_price_symbols(symbols)]
        rss_col = RSSNewsCollector(storage_paths=self.paths)
        dps_col = DPSAnnouncementsCollector(storage_paths=self.paths)
        processor = NewsNLPProcessor(storage_paths=self.paths)

        # Each source is optional: one source being down (e.g. the PSX announcements page
        # dropping the connection) must not throw away news from the other.
        parts: list[str] = []
        errors: list[str] = []
        try:
            rss_res = self._execute_with_retry(
                lambda: rss_col.fetch_all(dry_run=False),
                step_name="collect_news_rss",
            )
            parts.append(f"{rss_res.new_articles_added} RSS")
        except Exception as exc:
            errors.append(f"RSS news: {exc}")
        try:
            dps_res = self._execute_with_retry(
                # The announcements search endpoint refuses scripts (HTTP 403), so read
                # each tracked company's PSX page, which is plain HTML.
                lambda: dps_col.fetch_company_announcements(symbols, dry_run=False),
                step_name="collect_news_dps",
            )
            parts.append(f"{dps_res.new_announcements_added} DPS")
            if dps_res.new_figures:
                parts.append(f"{dps_res.new_figures} new quarters or years of company figures")
        except Exception as exc:
            errors.append(f"PSX announcements: {exc}")

        if not parts:
            raise RuntimeError("All news sources failed. " + "; ".join(errors))

        try:
            events = self._execute_with_retry(
                lambda: update_events(self.paths), step_name="collect_events"
            )
            parts.append(f"calendar (payouts: {events['payouts']}, meetings: {events['meetings']})")
        except Exception as exc:
            errors.append(f"dividend and meeting calendar: {exc}")
        try:
            # One request to PSX and no second try: the next daily run reads the same list.
            parts.append(f"{update_announced(self.paths)} new numbers from PSX's results list")
        except Exception as exc:
            errors.append(f"PSX results list: {exc}")

        proc_res = processor.process_all(dry_run=False)
        msg = f"Ingested {', '.join(parts)}, created {proc_res.new_signals_created} signals"
        if errors:
            msg += " (skipped " + "; ".join(errors) + ")"
            logger.warning(msg)
        return msg

    def _step_update_macro(self, dry_run: bool) -> str:
        """Step 3: Synchronize USD/PKR, Brent crude, KIBOR, and policy rates."""
        if dry_run:
            return "[DRY-RUN] Simulated macroeconomic indicator synchronization"

        from psx_predictor.macro.storage import MacroStorage

        storage = MacroStorage(storage_paths=self.paths)
        summary = self._execute_with_retry(
            lambda: storage.update(dry_run=False),
            step_name="update_macro",
        )
        msg = (
            f"Synchronized macroeconomic indicators: {len(summary.indicators_updated)} series, "
            f"latest session {summary.latest_session or 'N/A'}"
        )
        if summary.missing_required_indicators:
            # Data that did arrive is already saved; earlier saved values are kept for the rest.
            raise RuntimeError(
                "No fresh data for "
                + ", ".join(summary.missing_indicators)
                + "; kept previously saved values. "
                + msg
            )
        if summary.missing_optional_indicators:
            msg += (
                " (no fresh data for "
                + ", ".join(summary.missing_optional_indicators)
                + "; kept previously saved values)"
            )
            logger.warning(msg)
        from psx_predictor.monitoring.reference_data import reference_data_warnings

        for warning in reference_data_warnings(storage_paths=self.paths):
            logger.warning(warning)
            msg += f" Note: {warning}"
        return msg

    def _step_build_features(self, dry_run: bool) -> str:
        """Step 4: Rebuild technical and multi-modal combined feature vectors."""
        symbols = self._target_symbols or [s.symbol for s in self.config.get_enabled_stocks()]
        if dry_run:
            return f"[DRY-RUN] Simulated feature generation for {len(symbols)} stocks"

        from psx_predictor.features.builder import TechnicalFeatureBuilder
        from psx_predictor.features.merger import MultiModalFeatureMerger

        builder = TechnicalFeatureBuilder(storage_paths=self.paths)
        builder.build_universe(symbols=symbols, save=True, with_targets=True)

        merger = MultiModalFeatureMerger(storage_paths=self.paths)
        merge_res = merger.merge_universe(symbols=symbols, save=True)

        msg = f"Built technical & combined features for {len(merge_res['symbols'])} stocks"
        try:
            from psx_predictor.flows.futures import FuturesStore

            fut = FuturesStore(self.paths).update(underlyings=symbols, max_days=40)
            if fut["stored"]:
                msg += f"; futures data for {fut['stored']} new session(s)"
        except Exception as exc:  # optional data; never fail the run
            logger.warning(f"Could not update futures data: {exc}")
        try:
            from psx_predictor.quant.smart_money import load_prices, scan

            board = scan(load_prices(self.paths, symbols))
            if not board.empty:
                out_dir = self.paths["reports"]
                out_dir.mkdir(parents=True, exist_ok=True)
                board.to_csv(out_dir / "smart_money_scan.csv", index=False)
                msg += f"; smart money scores for {len(board)} stocks"
        except Exception as exc:  # the scores are a display aid; never fail the run
            logger.warning(f"Could not save smart money scores: {exc}")
        return msg

    def _step_generate_predictions(self, dry_run: bool) -> str:
        """Step 5: Run model inference across active universe and record forecasts."""
        symbols = self._target_symbols or [s.symbol for s in self.config.get_enabled_stocks()]
        if dry_run:
            return f"[DRY-RUN] Simulated inference for {len(symbols)} stocks"

        from psx_predictor.predictions.predictor import LivePredictor

        followed = [s.symbol for s in self.config.get_enabled_stocks()]
        predictor = LivePredictor(storage_paths=self.paths, symbols=followed)
        count = 0
        for sym in symbols:
            try:
                predictor.generate_prediction(sym, log_to_registry=True)
                count += 1
            except Exception as exc:
                logger.warning(f"Could not generate prediction for {sym}: {exc}")

        msg = f"Generated and registered forward predictions for {count}/{len(symbols)} stocks"
        if self._target_symbols is None:
            try:
                msg += f"; ten-day ranking of {predictor.shared.log_ten_day()} stocks"
            except Exception as exc:  # an experiment must not fail the day's forecasts
                logger.warning(f"Could not save the ten-day ranking: {exc}")
        return msg

    def _step_audit_predictions(self, dry_run: bool) -> str:
        """Step 6: Reconcile yesterday's predictions against today's realized returns."""
        if dry_run:
            return "[DRY-RUN] Simulated prediction outcome reconciliation and Brier scoring"

        from psx_predictor.predictions.auditor import PredictionAuditor

        auditor = PredictionAuditor(storage_paths=self.paths)
        _, summary = auditor.reconcile()
        brier_str = f"{summary.brier_score:.4f}" if summary.brier_score is not None else "N/A"
        return (
            f"Audited {summary.total_records} predictions ({summary.resolved_records} resolved): "
            f"Hit Rate {summary.hit_rate * 100:.1f}% on {summary.scored_calls} fair calls"
            + (
                f" ({summary.rule}: {summary.rule_rate * 100:.1f}%)"
                if summary.rule_rate is not None
                else ""
            )
            + f", Brier {brier_str}"
        )

    def _step_paper_trading(self, dry_run: bool) -> str:
        """Step 7: Note what each paper account wants next, and update their results."""
        if dry_run:
            return "[DRY-RUN] Simulated paper trading update"
        if self._target_symbols is not None:
            return "Paper trading needs all followed stocks, so this run left it as it was"

        from psx_predictor.paper.accounts import update_paper

        symbols = [s.symbol for s in self.config.get_enabled_stocks()]
        done = update_paper(self.paths, symbols)
        traded = 0
        if not done.result.trades.empty:
            newest = str(done.result.values["session"].max())
            traded = int((done.result.trades["session"] == newest).sum())
        return f"{done.note} {traded} paper trades filled in the last session"

    def _step_rank_stocks(self, dry_run: bool) -> str:
        """Step 8: Save today's ranking and ask for research where it is missing or old."""
        if dry_run:
            return "[DRY-RUN] Simulated ranking"
        if self._target_symbols is not None:
            return "The ranking needs all followed stocks, so this run left it as it was"

        from psx_predictor.research.due import refresh_requests
        from psx_predictor.research.facts import load_facts
        from psx_predictor.research.ranking import changes_since, load_ratings, rate, save_ratings
        from psx_predictor.research.store import ResearchStore

        symbols = [s.symbol for s in self.config.get_enabled_stocks()]
        today = self._local_today()
        files = ResearchStore(research_dir=self.paths["root"] / "research").scan()
        facts = load_facts(self.paths, today, symbols, files)
        table = rate(facts.values())
        if table.empty:
            parts = ["Too few company figures for a ranking"]
        else:
            counts = table["rating"].value_counts()
            parts = [
                f"Ranked {len(table)} stocks: "
                + ", ".join(f"{int(counts.get(r, 0))} {r}" for r in ("BUY", "HOLD", "SELL"))
            ]
            if save_ratings(self.paths, table):
                moved = changes_since(load_ratings(self.paths))
                if len(moved):
                    parts.append(
                        "changed: "
                        + ", ".join(
                            f"{r.symbol} {r.before} to {r.now}"
                            for r in moved.itertuples(index=False)
                        )
                    )
        made = refresh_requests(self.paths, symbols, files, facts, today)
        if made:
            parts.append("asked for new research on " + ", ".join(d.symbol for d in made))
        return "; ".join(parts)

    def _extra_price_symbols(self, symbols: list[str]) -> list[str]:
        """Stocks outside the followed list whose prices are still needed: the user's own
        shares and what the paper accounts hold."""
        from psx_predictor.paper.accounts import held_symbols as paper_held
        from psx_predictor.portfolio.holdings import held_symbols as own_held

        try:
            wanted = {*own_held(self.paths), *paper_held(self.paths)}
        except Exception as exc:
            logger.warning(f"Could not read which extra stocks are held: {exc}")
            return []
        return sorted(wanted - set(symbols))

    @property
    def _retrain_state_file(self) -> Path:
        return self.paths["models"] / "retrain_state.json"

    def last_retrain_date(self) -> Optional[datetime.date]:
        """Date (market tz) of the last weekly model refresh, or None if never run."""
        try:
            state = json.loads(self._retrain_state_file.read_text(encoding="utf-8"))
            return datetime.date.fromisoformat(state["last_retrain"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _step_retrain_models(self, dry_run: bool) -> str:
        """Step 8 (weekly): train the shared model again and save it for the daily forecasts."""
        followed = [s.symbol for s in self.config.get_enabled_stocks()]
        if dry_run:
            return f"[DRY-RUN] Simulated weekly training of the model for {len(followed)} stocks"

        from psx_predictor.models import shared

        shared.prepare_features(self.paths, followed)
        panel = shared.load_panel(self.paths, followed)
        rows = 0 if panel.empty else len(shared.NextDayModel().training_rows(panel))
        if rows < shared.MIN_TRAIN_ROWS:
            return (
                f"Not enough history for the shared model yet ({rows} of "
                f"{shared.MIN_TRAIN_ROWS} stock-days); each stock uses its own model"
            )
        models = shared.train(panel, self._local_today())
        models.save(self.paths)

        self._retrain_state_file.parent.mkdir(parents=True, exist_ok=True)
        self._retrain_state_file.write_text(
            json.dumps(
                {
                    "last_retrain": self._local_today().isoformat(),
                    "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "stocks": models.info.stocks,
                    "stock_days": models.info.stock_days,
                    "data_to": models.info.data_to,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return (
            f"Trained the shared model on {models.info.stock_days:,} stock-days of "
            f"{models.info.stocks} stocks up to {models.info.data_to}"
        )

    def run_daily_pipeline(
        self,
        dry_run: bool = False,
        continue_on_error: bool = False,
        symbols: Optional[list[str]] = None,
        skip_non_trading_days: bool = False,
        run_date: Optional[datetime.date] = None,
        only_steps: Optional[list[DailyPipelineStep]] = None,
    ) -> Optional[PipelineRunReport]:
        """Execute end-to-end daily operational routine in strict topological sequence.

        Args:
            dry_run: Simulate every step without network access or disk writes.
            continue_on_error: Keep running later steps after a step fails.
            symbols: Optional subset of tickers (defaults to all enabled stocks).
            skip_non_trading_days: Do nothing on weekends and PSX holidays. Used by the
                scheduler daemon and by external schedulers such as Windows Task Scheduler.
            run_date: Date to check against the PSX calendar (defaults to today in the
                configured timezone).
            only_steps: Run just these steps (in pipeline order). The run is logged as
                partial, so it never counts as the day's full run for --catch-up.
                Naming retrain_models here runs it even when the weekly refresh isn't due.

        Returns:
            The run report, or None when the run was skipped because PSX is closed.
        """
        if skip_non_trading_days:
            today = run_date or self._local_today()
            if not PSXMarketCalendar().is_trading_day(today):
                msg = f"Skipping daily pipeline: PSX is closed on {today.isoformat()}."
                logger.info(msg)
                self.console.print(f"[yellow]{msg}[/yellow]")
                return None

        if symbols is not None:
            self._target_symbols = symbols
        start_time = datetime.datetime.now(datetime.timezone.utc)
        start_perf = time.perf_counter()
        tasks: list[PipelineTaskResult] = []
        aborted = False

        steps = [
            DailyPipelineStep.UPDATE_PRICES,
            DailyPipelineStep.COLLECT_NEWS,
            DailyPipelineStep.UPDATE_MACRO,
            DailyPipelineStep.BUILD_FEATURES,
            DailyPipelineStep.GENERATE_PREDICTIONS,
            DailyPipelineStep.AUDIT_PREDICTIONS,
            DailyPipelineStep.PAPER_TRADING,
            DailyPipelineStep.RANK_STOCKS,
        ]
        partial = False
        if only_steps:
            wanted = set(only_steps)
            partial = not set(steps).issubset(wanted)
            steps = [s for s in [*steps, DailyPipelineStep.RETRAIN_MODELS] if s in wanted]
        elif retrain_due(run_date or self._local_today(), self.last_retrain_date()):
            # Weekly refresh of the saved models, after the day's forecasts are out.
            steps.append(DailyPipelineStep.RETRAIN_MODELS)

        self.console.print(
            f"Starting Daily EOD Pipeline Orchestrator | "
            f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]EXECUTE[/green]'}"
        )

        for step in steps:
            if aborted:
                tasks.append(
                    PipelineTaskResult(
                        step=step,
                        status="SKIPPED",
                        duration_seconds=0.0,
                        message="Skipped due to prior step failure.",
                    )
                )
                continue

            result = self.run_step(step, dry_run=dry_run)
            tasks.append(result)

            # Without the day's prices the later steps would only repeat yesterday's work
            # and log the same forecasts again, so the run stops and is tried again later.
            if result.status == "FAILED" and (result.stop_run or not continue_on_error):
                aborted = True

        end_time = datetime.datetime.now(datetime.timezone.utc)
        total_duration = time.perf_counter() - start_perf
        overall_success = all(t.status == "SUCCESS" for t in tasks)

        report = PipelineRunReport(
            started_at=start_time.isoformat(),
            ended_at=end_time.isoformat(),
            duration_seconds=total_duration,
            success=overall_success,
            tasks=tasks,
            dry_run=dry_run,
            partial=partial,
        )

        # Append execution record to pipeline.log
        self._append_log(report)

        # Print visual Rich summary table
        self._display_summary(report)
        if not dry_run and not partial and self._target_symbols is None:
            self._notify(report)

        return report

    def _notify(self, report: PipelineRunReport) -> None:
        """Save the day's summary and show it as a Windows notification."""
        if not self.config.settings.notify:
            return
        from psx_predictor.monitoring.reference_data import reference_data_warnings
        from psx_predictor.scheduler.notify import notify_run

        try:
            warnings = reference_data_warnings(storage_paths=self.paths)
            alert = notify_run(report, self.paths, warnings)
            logger.info(f"Alert: {alert.text}")
        except Exception as exc:  # an alert must never turn a good run into a failed one
            logger.warning(f"Could not send the daily alert: {exc}")

    def _local_today(self) -> datetime.date:
        """Today's date in the configured market timezone (Asia/Karachi by default)."""
        tz = ZoneInfo(self.config.settings.timezone)
        return datetime.datetime.now(tz).date()

    def _runs_logged_since(self, start: datetime.datetime) -> list[dict[str, Any]]:
        """Full live runs in pipeline.log that started at or after `start`, oldest first.

        Each entry gets a `_started` key with the start time in the market timezone.
        """
        if not self.log_file.exists():
            return []
        tz = ZoneInfo(self.config.settings.timezone)
        runs: list[dict[str, Any]] = []
        for line in self.log_file.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                started = datetime.datetime.fromisoformat(entry["started_at"]).astimezone(tz)
            except (ValueError, KeyError, TypeError):
                continue
            if started >= start and not entry.get("dry_run") and not entry.get("partial"):
                entry["_started"] = started
                runs.append(entry)
        return runs

    def catch_up_decision(self, now: Optional[datetime.datetime] = None) -> tuple[bool, str]:
        """Decide whether a catch-up check should start the daily pipeline now.

        The run belongs to the newest session whose prices should be out (17:00 PKT Mon-Thu,
        18:00 PKT Fri). It is due from then until the next session opens, so a day missed
        because the laptop was off is made up in the evening, at night, on the weekend or
        early in the morning, and the forecast still exists before the market opens. A
        failed run is retried up to MAX_RUNS_PER_DAY times a day. Safe to call as often as
        every few minutes.

        Returns:
            (should_run, reason)
        """
        tz = ZoneInfo(self.config.settings.timezone)
        local_now = (now or datetime.datetime.now(tz)).astimezone(tz)
        today = local_now.date()
        calendar = PSXMarketCalendar()

        def due_from(day: datetime.date) -> datetime.datetime:
            return datetime.datetime.combine(day, eod_run_time(day), tzinfo=tz)

        session = today
        if not calendar.is_trading_day(today) or local_now < due_from(today):
            session = calendar.previous_trading_day(today)
        next_session = calendar.next_trading_day(session)

        runs = self._runs_logged_since(due_from(session))
        if any(r.get("success") for r in runs):
            return False, f"Already completed successfully for {session.isoformat()}."
        if local_now >= calendar.open_time(next_session):
            return False, (
                f"Too early: today's run starts after {eod_run_time(today).strftime('%H:%M')}, "
                f"and it is too late to make up {session.isoformat()} before the open."
            )
        failed_today = [r for r in runs if r["_started"].date() == today]
        if len(failed_today) >= MAX_RUNS_PER_DAY:
            return False, (
                f"Gave up for today after {len(failed_today)} failed attempts "
                f"for {session.isoformat()}."
            )
        return True, (
            f"Running daily pipeline for {session.isoformat()} (attempt {len(runs) + 1})."
        )

    def run_catch_up(self, now: Optional[datetime.datetime] = None) -> Optional[PipelineRunReport]:
        """Run the pipeline only if a run is due and the session's prices are out.

        The price check asks for one stock, so an hourly check before the prices are out
        costs a single request. It is not logged as a failed run.
        """
        should_run, reason = self.catch_up_decision(now)
        logger.info(reason)
        self.console.print(f"[cyan]{reason}[/cyan]")
        if not should_run:
            return None
        if not self._prices_published(now):
            msg = "The closing prices are not published yet; the next check tries again."
            logger.info(msg)
            self.console.print(f"[yellow]{msg}[/yellow]")
            return None
        return self.run_daily_pipeline(continue_on_error=True)

    def _prices_published(self, now: Optional[datetime.datetime] = None) -> bool:
        """Whether the newest session's closing prices are out."""
        from psx_predictor.processing.updater import IncrementalUpdater, last_completed_session

        symbols = self._target_symbols or [s.symbol for s in self.config.get_enabled_stocks()]
        updater = IncrementalUpdater(storage_paths=self.paths)
        at = (now or updater._now()).astimezone(ZoneInfo(self.config.settings.timezone))
        return updater.session_published(symbols, last_completed_session(at.date(), now=at))

    def _scheduled_run(self) -> Optional[PipelineRunReport]:
        """Entry point for cron triggers: skip holidays, keep going past failed steps."""
        return self.run_daily_pipeline(continue_on_error=True, skip_non_trading_days=True)

    def _append_log(self, report: PipelineRunReport) -> None:
        """Write execution audit record to data/pipeline.log."""
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(report.to_dict()) + "\n")
        except Exception as exc:
            logger.warning(f"Could not append to pipeline log {self.log_file}: {exc}")

    def _display_summary(self, report: PipelineRunReport) -> None:
        """Display formatted execution summary table to console."""
        table = Table(
            title=f"Daily EOD Pipeline Execution Summary (Total: {report.duration_seconds:.2f}s)",
            box=box.ROUNDED,
        )
        table.add_column("Order", justify="center", style="cyan")
        table.add_column("Step Name", style="white")
        table.add_column("Status", justify="center")
        table.add_column("Duration", justify="right", style="yellow")
        table.add_column("Details", style="dim")

        for idx, t in enumerate(report.tasks, 1):
            if t.status == "SUCCESS":
                status_str = "[bold green]SUCCESS[/bold green]"
            elif t.status == "FAILED":
                status_str = "[bold red]FAILED[/bold red]"
            else:
                status_str = "[dim]SKIPPED[/dim]"

            logger.info(f"{STEP_LABELS.get(t.step.value, t.step.value)}: {t.status}. {t.message}")
            table.add_row(
                str(idx),
                t.step.value,
                status_str,
                f"{t.duration_seconds:.2f}s",
                t.message[:75],
            )

        self.console.print(table)
        if report.success:
            self.console.print(
                "[bold green]Daily EOD pipeline completed successfully![/bold green]"
            )
        else:
            self.console.print("[bold red]Daily EOD pipeline encountered errors.[/bold red]")

    def start_daemon(self, blocking: bool = True) -> Any:
        """Initialize and run the long-running APScheduler process."""
        tz = self.config.settings.timezone
        triggers = create_cron_triggers(timezone=tz)

        scheduler: Any = BlockingScheduler() if blocking else BackgroundScheduler()

        scheduler.add_job(
            self._scheduled_run,
            trigger=triggers[0],
            id="psx_eod_mon_thu",
            name=f"PSX EOD Pipeline (Mon-Thu {EOD_RUN_TIME_MON_THU:%H:%M} PKT)",
            replace_existing=True,
        )
        scheduler.add_job(
            self._scheduled_run,
            trigger=triggers[1],
            id="psx_eod_fri",
            name=f"PSX EOD Pipeline (Fri {EOD_RUN_TIME_FRI:%H:%M} PKT)",
            replace_existing=True,
        )

        self.console.print(
            f"Started PSX Predictor Scheduler Daemon | Timezone: [cyan]{tz}[/cyan]\n"
            f"Scheduled Triggers:\n"
            f"  - Mon–Thu: [yellow]{EOD_RUN_TIME_MON_THU:%H:%M} PKT[/yellow]\n"
            f"  - Fri:     [yellow]{EOD_RUN_TIME_FRI:%H:%M} PKT[/yellow]\n"
            f"Press Ctrl+C to terminate."
        )

        if blocking:
            try:
                scheduler.start()
            except (KeyboardInterrupt, SystemExit):
                self.console.print("\n[yellow]Scheduler daemon stopped by user.[/yellow]")
        else:
            scheduler.start()

        return scheduler
