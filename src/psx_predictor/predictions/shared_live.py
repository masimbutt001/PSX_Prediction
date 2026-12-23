"""Today's forecasts from the shared model: the next session and the ten-day ranking.

The model is trained once a week and loaded from `data/models`; when the saved one is missing
or old it is trained on the spot. The ten-day ranking is an experiment: in the test on
2025-2026 its best stocks did not beat the others after trading costs. It is only logged, so
that its paper account can show whether that changes.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from psx_predictor.models import shared
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

OUTLOOK_FILE = "outlook_10d.parquet"
OUTLOOK_COLUMNS = ["session", "symbol", "chance", "rank", "stocks", "made_at", "model_version"]


@dataclass(frozen=True)
class NextDayForecast:
    """Chance that one stock closes higher in the session after `session`."""

    symbol: str
    session: dt.date
    chance: float
    reasons: dict[str, float]  # inputs that moved it most; positive pushes up


class SharedForecaster:
    """Loads (or trains) the shared model once and answers for single stocks."""

    def __init__(self, storage_paths: dict[str, Path], followed: Iterable[str]) -> None:
        self.storage_paths = storage_paths
        self.followed = [s.upper() for s in followed]
        self._models: Optional[shared.SharedModels] = None
        self._tried = False

    @property
    def models(self) -> Optional[shared.SharedModels]:
        """The trained models, or None when there is too little history to train on."""
        if not self._tried:
            self._tried = True
            self._models = shared.load(self.storage_paths)
            if self._models is None:
                self._models = self._train()
        return self._models

    def _train(self) -> Optional[shared.SharedModels]:
        try:
            shared.prepare_features(self.storage_paths, self.followed)
            panel = shared.load_panel(self.storage_paths, self.followed)
            if panel.empty:
                return None
            models = shared.train(panel)
        except ValueError as exc:
            logger.warning(f"Shared model not available: {exc}")
            return None
        models.save(self.storage_paths)
        return models

    def _features(self, symbol: str) -> pd.DataFrame:
        path = self.storage_paths["features_technical"] / f"{symbol}_tech_features.parquet"
        return read_parquet(path) if path.exists() else pd.DataFrame()

    def next_day(self, symbol: str) -> Optional[NextDayForecast]:
        """Forecast from the newest session of one stock; None when it cannot be made."""
        models = self.models
        if models is None:
            return None
        rows = shared.build_panel({symbol: self._features(symbol).tail(30)})
        if rows.empty:
            return None
        last = rows.tail(1)
        chance = float(models.next_day.predict(last)[0])
        if pd.isna(chance):
            return None
        return NextDayForecast(
            symbol,
            pd.Timestamp(last["trade_date"].iloc[0]).date(),
            chance,
            models.next_day.reasons(last)[0],
        )

    def ten_day(self) -> pd.DataFrame:
        """Followed stocks ranked by their chance to beat the middle one over ten sessions."""
        models = self.models
        if models is None:
            return pd.DataFrame(columns=OUTLOOK_COLUMNS)
        # Ranks need every stock of the day, but only the last days of each.
        frames = {s: self._features(s).tail(30) for s in self.followed}
        panel = shared.build_panel({s: f for s, f in frames.items() if not f.empty})
        if panel.empty:
            return pd.DataFrame(columns=OUTLOOK_COLUMNS)
        today = panel[panel["trade_date"] == panel["trade_date"].max()].copy()
        today["chance"] = models.ten_day.predict(today)
        today = today.dropna(subset=["chance"]).sort_values("chance", ascending=False)
        return pd.DataFrame(
            {
                "session": today["trade_date"].dt.strftime("%Y-%m-%d"),
                "symbol": today["symbol"],
                "chance": today["chance"].round(4),
                "rank": range(1, len(today) + 1),
                "stocks": len(today),
                "made_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "model_version": shared.MODEL_VERSION,
            }
        ).reset_index(drop=True)

    def log_ten_day(self) -> int:
        """Add today's ranking to the saved ones; returns the number of stocks ranked."""
        table = self.ten_day()
        if table.empty:
            return 0
        path = self.storage_paths["predictions"] / OUTLOOK_FILE
        if path.exists():
            table = pd.concat([read_parquet(path), table], ignore_index=True)
        write_parquet_atomic(table, path)
        return int(table["stocks"].iloc[-1])


def load_outlook(storage_paths: dict[str, Path]) -> pd.DataFrame:
    """Every saved ten-day ranking, oldest first; empty when there are none."""
    path = storage_paths["predictions"] / OUTLOOK_FILE
    return read_parquet(path) if path.exists() else pd.DataFrame(columns=OUTLOOK_COLUMNS)


def latest_outlook(
    outlook: pd.DataFrame, session: Optional[str] = None, before: Optional[dt.datetime] = None
) -> pd.DataFrame:
    """The last ranking for one session (default the newest), made before a given time."""
    if outlook.empty:
        return outlook
    rows = outlook[outlook["session"] == (session or outlook["session"].max())]
    if before is not None:
        rows = rows[pd.to_datetime(rows["made_at"], utc=True) < pd.Timestamp(before)]
    if rows.empty:
        return rows
    return rows[rows["made_at"] == rows["made_at"].max()].sort_values("rank")
