"""One model for all stocks: panel, training without look-ahead, scoring, saving."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psx_predictor.models import shared, shared_evaluation
from psx_predictor.models.split import SCALE_FREE_FEATURES
from psx_predictor.storage.paths import ensure_directories

STOCKS = [f"S{i:02d}" for i in range(14)]
SESSIONS = 700


def _frames(signal: float, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Stocks whose next move leans on today's rsi_14 (and the 10-day one on log_ret_20d)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-03", periods=SESSIONS)
    out = {}
    for sym in STOCKS:
        x = pd.DataFrame(
            rng.normal(size=(SESSIONS, len(SCALE_FREE_FEATURES))), columns=SCALE_FREE_FEATURES
        )
        slow = pd.Series(rng.normal(size=SESSIONS)).rolling(30, min_periods=1).mean() * 5
        x["log_ret_20d"] = slow
        move = 0.02 * rng.normal(size=SESSIONS)
        move[1:] += signal * 0.02 * x["rsi_14"].to_numpy()[:-1]
        move[1:] += signal * 0.006 * slow.to_numpy()[:-1]
        close = 100 * np.exp(np.cumsum(move))
        x["trade_date"] = days.date
        x["close"] = close
        x["open"] = close
        x["adjusted_close"] = close
        out[sym] = x
    return out


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return shared.build_panel(_frames(signal=0.6))


def test_ranks_and_targets_only_use_index_members() -> None:
    frames = _frames(0.0)
    out_day = pd.Timestamp("2022-06-01")
    members = {
        s: (lambda days: np.ones(len(list(days)), dtype=bool)) for s in STOCKS
    }
    members["S00"] = lambda days: (pd.to_datetime(pd.Series(list(days))) < out_day).to_numpy()
    p = shared.build_panel(frames, members)
    left = p[(p["symbol"] == "S00") & (p["trade_date"] >= out_day)]
    assert not left["in_index"].any()
    assert left["rank_rsi_14"].isna().all()
    day = p[(p["trade_date"] == p["trade_date"].iloc[300]) & p["in_index"]]
    assert day["rank_rsi_14"].max() == pytest.approx(0.5)
    # The middle stock's lead over the middle stock is zero by definition.
    assert day["excess"].median() == pytest.approx(0.0, abs=1e-12)


def test_training_only_sees_results_known_before_the_cut(panel: pd.DataFrame) -> None:
    cut = pd.Timestamp("2023-06-01")
    for model in (shared.NextDayModel(), shared.TenDayModel()):
        rows = model.training_rows(panel, cut)
        assert (rows[model.known_col] < cut).all()
    ten = shared.TenDayModel().training_rows(panel, cut)
    # The last ten sessions before the cut have no known ten-day result yet.
    assert ten["trade_date"].max() < cut - pd.Timedelta(days=13)


def test_models_find_a_real_pattern_and_explain_it(panel: pd.DataFrame) -> None:
    f = shared_evaluation.walk_forward(panel, "2023-10-01", "2024-07-01")
    score = shared_evaluation.score_next_day(f, "next_day", "shared")
    assert score.auc > 0.6
    assert score.brier < score.base_brier
    assert score.hit_rate > score.rule_rate
    ten = shared_evaluation.score_ten_day(f, "top 5")
    assert ten.order_skill > 0.1
    assert ten.lead > 0
    assert ten.lead_after_costs < ten.lead

    model = shared.NextDayModel()
    model.fit(panel)
    rows = panel.groupby("symbol").tail(1)
    assert "rsi_14" in model.reasons(rows)[0]


def test_without_a_pattern_the_forecast_stays_near_the_average() -> None:
    noise = shared.build_panel(_frames(0.0, seed=3))
    model = shared.NextDayModel()
    model.fit(noise)
    chances = model.predict(noise.groupby("symbol").tail(1))
    assert model.calibration.strength < 0.4
    assert np.abs(chances - model.calibration.average).max() < 0.06


def test_save_load_and_expiry(panel: pd.DataFrame, tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    today = dt.date(2024, 9, 6)
    models = shared.train(panel, today=today)
    models.save(paths)
    rows = panel.groupby("symbol").tail(1)
    again = shared.load(paths, today=today + dt.timedelta(days=7))
    assert again is not None
    np.testing.assert_allclose(again.next_day.predict(rows), models.next_day.predict(rows))
    np.testing.assert_allclose(again.ten_day.predict(rows), models.ten_day.predict(rows))
    assert shared.load(paths, today=today + dt.timedelta(days=30)) is None
    (paths["models"] / shared.MODEL_FILE).write_bytes(b"broken")
    assert shared.load(paths, today=today) is None


def test_too_little_history_is_refused() -> None:
    small = {s: f.head(60) for s, f in _frames(0.0).items()}
    with pytest.raises(ValueError, match="stock-days"):
        shared.train(shared.build_panel(small))


def test_quarters_cover_the_period_without_gaps() -> None:
    q = shared_evaluation.quarters("2025-01-01", "2025-08-15")
    assert [a.date() for a, _ in q] == [
        dt.date(2025, 1, 1),
        dt.date(2025, 4, 1),
        dt.date(2025, 7, 1),
    ]
    assert q[-1][1] == pd.Timestamp("2025-08-15")
    assert all(q[i][1] == q[i + 1][0] for i in range(len(q) - 1))
