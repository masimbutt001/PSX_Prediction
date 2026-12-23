"""Tests for the fair track record: which forecasts count, and the simple rule beside them."""

from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest

from psx_predictor.monitoring.calibration import CalibrationTracker
from psx_predictor.predictions.auditor import PredictionAuditor
from psx_predictor.predictions.registry import PredictionRegistry
from psx_predictor.predictions.track_record import fair_calls, scoreboard, scored_calls
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories


def _row(
    symbol: str,
    target: str,
    made: str,
    signal: str = "SELL",
    move: Optional[float] = None,
    up: float = 0.4,
) -> dict[str, Any]:
    right = None
    if move is not None:
        right = {"BUY": move > 0, "SELL": move <= 0}.get(signal, abs(move) <= 0.0075)
    return {
        "prediction_id": f"{symbol}-{target}-{made}",
        "symbol": symbol,
        "generated_at": made,
        "target_date": target,
        "model_name": "test",
        "up_probability": up,
        "signal": signal,
        "realized_outcome": move,
        "is_correct": right,
    }


def test_last_call_before_the_open_counts() -> None:
    # Wed 23 Dec 2026 opens at 09:15 PKT, which is 04:15 UTC
    preds = pd.DataFrame(
        [
            _row("OGDC", "2026-12-23", "2026-12-22T12:05:00+00:00", "BUY", 0.01, up=0.6),
            _row("OGDC", "2026-12-23", "2026-12-23T04:14:00+00:00", "SELL", 0.01, up=0.3),
            _row("OGDC", "2026-12-23", "2026-12-23T11:03:00+00:00", "BUY", 0.01, up=0.9),
        ]
    )
    calls = fair_calls(preds)
    assert len(calls) == 1
    assert calls["up_probability"].iloc[0] == 0.3 and bool(calls["on_time"].iloc[0])


def test_call_made_after_the_open_is_shown_but_never_scored() -> None:
    preds = pd.DataFrame(
        [
            _row("PPL", "2026-12-23", "2026-12-23T11:03:00+00:00", "BUY", 0.02),
            _row("PPL", "2026-12-24", "2026-12-23T12:10:00+00:00", "BUY"),
        ]
    )
    calls = fair_calls(preds).set_index("target_date")
    assert not calls.loc["2026-12-23", "on_time"] and calls.loc["2026-12-24", "on_time"]
    assert scored_calls(preds).empty


def test_scoreboard_compares_with_the_better_simple_rule() -> None:
    moves = {"A": -0.01, "B": -0.02, "C": 0.03, "D": -0.01}
    signals = {"A": "SELL", "B": "BUY", "C": "SELL", "D": "HOLD"}
    preds = pd.DataFrame(
        [
            _row(s, "2026-12-22", "2026-12-21T12:05:00+00:00", signals[s], m)
            for s, m in moves.items()
        ]
    )
    board = scoreboard(scored_calls(preds))
    assert (board.scored, board.directional, board.holds) == (4, 3, 1)
    assert board.hit_rate == pytest.approx(1 / 3)
    assert board.rule == "always SELL" and board.rule_rate == pytest.approx(2 / 3)
    assert board.edge == pytest.approx(-1 / 3)
    assert board.verdict == "Not better than the simple rule."


def test_a_short_lead_is_called_luck_and_a_long_one_is_not() -> None:
    def record(days: int) -> pd.DataFrame:
        rows = []
        for i, day in enumerate(pd.bdate_range("2026-04-01", periods=days)):
            target = day.date().isoformat()
            made = f"{(day - pd.Timedelta(days=1)).date().isoformat()}T12:05:00+00:00"
            up = i % 2 == 0
            move = 0.01 if up else -0.01
            right = i % 10 != 0
            signal = "BUY" if up == right else "SELL"
            rows.append(_row("OGDC", target, made, signal, move))
        return scored_calls(pd.DataFrame(rows))

    assert "could still be luck" in scoreboard(record(12)).verdict
    assert "more than luck" in scoreboard(record(80)).verdict


def test_empty_scoreboard() -> None:
    board = scoreboard(scored_calls(pd.DataFrame()))
    assert board.hit_rate is None and board.edge is None and board.scored == 0


def test_audit_and_calibration_ignore_reruns_and_late_calls(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path / "data")
    prices = pd.DataFrame(
        {
            "trade_date": ["2026-12-21", "2026-12-22", "2026-12-23"],
            "close": [100.0, 99.0, 98.0],
        }
    )
    write_parquet_atomic(prices, paths["processed_prices"] / "OGDC.parquet")
    preds = pd.DataFrame(
        [
            _row("OGDC", "2026-12-22", "2026-12-21T12:05:00+00:00", "BUY", up=0.6),
            _row("OGDC", "2026-12-22", "2026-12-21T13:05:00+00:00", "SELL", up=0.2),
            _row("OGDC", "2026-12-23", "2026-12-23T11:03:00+00:00", "BUY", up=0.9),
        ]
    )
    write_parquet_atomic(preds, PredictionRegistry(paths).predictions_file)

    _, summary = PredictionAuditor(paths).reconcile()
    assert summary.total_records == 3 and summary.resolved_records == 3
    assert summary.scored_calls == 1
    assert summary.hit_rate == 1.0 and summary.rule == "always SELL"
    assert summary.brier_score == pytest.approx(0.04)
    assert CalibrationTracker(paths).evaluate_predictions().total_samples == 1
