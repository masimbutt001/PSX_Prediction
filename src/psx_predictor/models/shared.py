"""One model for all KMI-30 stocks, trained on every stock's history together.

A model per stock learns from about 1,200 sessions, too few to find weak patterns. Here every
stock-day teaches the same model, which works because the inputs do not depend on the price
level (`SCALE_FREE_FEATURES`). Two forecasts come out of it:

* the next session's direction for each stock (`NextDayModel`),
* the chance that a stock does better than the middle KMI-30 stock over the next ten
  sessions (`TenDayModel`), which also looks at how each stock ranks against the others today.

Only stock-days on which the stock was in the index are used, so companies that later left the
index are part of the history and today's winners are not over-represented.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger
from sklearn.linear_model import LogisticRegression

from psx_predictor.models.split import SCALE_FREE_FEATURES
from psx_predictor.storage.parquet_io import read_parquet

HORIZON = 10
MODEL_VERSION = "2.0.0"
MODEL_NAME = "Shared XGBoost"
MODEL_FILE = "shared_models.joblib"
# A saved model older than this is trained again before it is used.
MAX_MODEL_AGE_DAYS = 10
# Fewer stocks than this on a day make a rank meaningless.
MIN_STOCKS_FOR_RANKS = 10
# Fewer stock-days than this are not enough to train on.
MIN_TRAIN_ROWS = 2000

# Read as "where does this stock stand among the KMI-30 today", from -0.5 to 0.5.
RANK_SOURCES: list[str] = [
    "log_ret_1d",
    "log_ret_5d",
    "log_ret_20d",
    "volatility_20d",
    "rel_volume_20",
    "rsi_14",
    "price_to_sma_50",
    "price_to_sma_200",
    "cmf_20",
    "bb_bandwidth",
]
RANK_FEATURES: list[str] = [f"rank_{c}" for c in RANK_SOURCES]

NEXT_DAY_FEATURES: list[str] = SCALE_FREE_FEATURES
TEN_DAY_FEATURES: list[str] = RANK_FEATURES

# Sessions held back, in three steps, to learn how sure the model may be.
CALIBRATION_SESSIONS = 375
CALIBRATION_FOLDS = 3

Membership = Callable[[Iterable[Any]], np.ndarray]


# ------------------------------------------------------------------------------- data


def build_panel(
    frames: dict[str, pd.DataFrame],
    membership: Optional[dict[str, Membership]] = None,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Stack the stocks' feature tables and add ranks and targets.

    Added columns: ``in_index``; ``next_ret`` (next close against this close); ``fwd_ret``
    and ``excess`` (return over ``horizon`` sessions, alone and minus the middle stock's);
    ``trade_ret`` (buy at the next open, sell at the open ``horizon`` sessions later); and
    ``next_known`` / ``fwd_known``, the dates on which those results became known.
    """
    parts: list[pd.DataFrame] = []
    for sym, raw in sorted(frames.items()):
        if raw.empty:
            continue
        df = raw.sort_values("trade_date").reset_index(drop=True)
        missing = [c for c in SCALE_FREE_FEATURES if c not in df.columns]
        if missing:
            logger.warning(f"{sym}: left out of the shared model, no {', '.join(missing[:3])}")
            continue
        days = pd.to_datetime(df["trade_date"])
        adj = df["adjusted_close"].astype(float)
        open_adj = df["open"].astype(float) * (adj / df["close"].astype(float))
        out = df[SCALE_FREE_FEATURES].astype(float).copy()
        mask = membership[sym](days) if membership and sym in membership else True
        out.insert(0, "symbol", sym)
        out.insert(1, "trade_date", days)
        out["in_index"] = mask
        out["next_ret"] = adj.shift(-1) / adj - 1.0
        out["next_known"] = days.shift(-1)
        out["fwd_ret"] = adj.shift(-horizon) / adj - 1.0
        out["fwd_known"] = days.shift(-horizon)
        out["trade_ret"] = open_adj.shift(-horizon - 1) / open_adj.shift(-1) - 1.0
        parts.append(out)
    if not parts:
        return pd.DataFrame()
    panel = pd.concat(parts, ignore_index=True)

    member = panel["in_index"].to_numpy(dtype=bool)
    day = panel["trade_date"]
    enough = panel["in_index"].astype(int).groupby(day).transform("sum") >= MIN_STOCKS_FOR_RANKS
    for col in RANK_SOURCES:
        values = panel[col].where(member)
        panel[f"rank_{col}"] = (values.groupby(day).rank(pct=True) - 0.5).where(enough)
    middle = panel["fwd_ret"].where(member).groupby(day).transform("median")
    panel["excess"] = panel["fwd_ret"] - middle
    return panel


def load_panel(
    storage_paths: dict[str, Path],
    symbols: Iterable[str],
    use_past_members: bool = True,
) -> pd.DataFrame:
    """Panel from the saved feature files: the followed stocks plus past KMI-30 members.

    A followed stock counts as a member on the newest session even when the saved list is a
    few days behind the configuration.
    """
    from psx_predictor.backtesting.universe import load_test_universe

    followed = [s.upper() for s in symbols]
    folder = storage_paths["features_technical"]

    def read(sym: str) -> pd.DataFrame:
        path = folder / f"{sym}_tech_features.parquet"
        return read_parquet(path) if path.exists() else pd.DataFrame()

    frames = {s: f for s in followed if not (f := read(s)).empty}
    membership: dict[str, Membership] = {}
    if use_past_members:
        universe = load_test_universe(storage_paths, followed, read)
        membership = dict(universe.membership)
        frames.update(universe.prices)
        if universe.point_in_time:
            never: Membership = lambda days: np.zeros(len(list(days)), dtype=bool)  # noqa: E731
            for sym in frames:
                membership.setdefault(sym, never)
    panel = build_panel(frames, membership)
    if panel.empty or not membership:
        return panel
    newest = panel["trade_date"].max()
    today = panel["symbol"].isin(followed) & (panel["trade_date"] == newest)
    if bool((today & ~panel["in_index"].astype(bool)).any()):
        membership = {
            s: (_member_from(m, newest) if s in followed else m) for s, m in membership.items()
        }
        panel = build_panel(frames, membership)
    return panel


def prepare_features(storage_paths: dict[str, Path], symbols: Iterable[str]) -> list[str]:
    """Build missing or outdated feature files of the followed stocks and past members.

    The daily run only builds features for the followed stocks. Returns the stocks built.
    """
    from psx_predictor.collectors.kmi30_members import KMI30Members
    from psx_predictor.features.builder import TechnicalFeatureBuilder

    wanted = {s.upper() for s in symbols} | set(KMI30Members(storage_paths).ever_members())
    builder = TechnicalFeatureBuilder(storage_paths=storage_paths)
    built: list[str] = []
    for sym in sorted(wanted):
        prices = storage_paths["processed_prices"] / f"{sym}.parquet"
        features = storage_paths["features_technical"] / f"{sym}_tech_features.parquet"
        if not prices.exists():
            continue
        if features.exists() and features.stat().st_mtime >= prices.stat().st_mtime:
            continue
        try:
            builder.build_for_symbol(sym)
            built.append(sym)
        except Exception as exc:
            logger.warning(f"Could not build features for {sym}: {exc}")
    return built


def _member_from(base: Membership, day: pd.Timestamp) -> Membership:
    def in_index(days: Iterable[Any]) -> np.ndarray:
        when = pd.to_datetime(pd.Series(list(days)))
        return np.asarray(base(when) | (when >= day).to_numpy(), dtype=bool)

    return in_index


# ----------------------------------------------------------------------------- models


def _xgb(seed: int = 0, **changes: Any) -> xgb.XGBClassifier:
    params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.7,
        "colsample_bytree": 0.5,
        "min_child_weight": 50,
        "random_state": seed,
        "n_jobs": -1,
        "eval_metric": "logloss",
    }
    return xgb.XGBClassifier(**{**params, **changes})


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-4, 1 - 1e-4)
    return np.asarray(np.log(clipped / (1 - clipped)))


@dataclass
class _Calibration:
    """Pulls forecasts towards the average chance by as much as past sessions call for.

    Only the spread is learned. The average chance itself comes from the whole history: the
    share of up days in the last year or so says little about the next quarter.
    """

    strength: float = 1.0  # 0 = always the average chance, 1 = trust the raw score
    average: float = 0.5

    def apply(self, raw: np.ndarray) -> np.ndarray:
        middle = _logit(np.array([self.average]))[0]
        return np.asarray(1.0 / (1.0 + np.exp(-(middle + self.strength * (_logit(raw) - middle)))))

    @classmethod
    def learn(
        cls, folds: list[tuple[np.ndarray, np.ndarray, float]], average: float
    ) -> _Calibration:
        """Pick the strength with the smallest error on sessions the model had not seen.

        ``folds`` holds (raw scores, what happened, average chance in that fold's training).
        """
        if not folds:
            return cls(0.0, average)

        def error(strength: float) -> float:
            losses = []
            for raw, happened, middle in folds:
                p = cls(strength, middle).apply(raw)
                losses.append(-np.log(np.where(happened == 1, p, 1 - p)))
            return float(np.concatenate(losses).mean())

        return cls(min(np.arange(0.0, 1.51, 0.05), key=error), average)


class _SharedModel:
    """Training with a time-ordered calibration step; subclasses define the learner."""

    features: list[str]
    result_col: str
    known_col: str

    def __init__(self) -> None:
        self.calibration = _Calibration()
        self.rows_ = 0
        self.stocks_ = 0

    # -- defined by the subclasses
    def _fit_raw(self, X: pd.DataFrame, y: np.ndarray) -> Any:
        raise NotImplementedError

    def _raw(self, fitted: Any, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    # -- shared
    def training_rows(self, panel: pd.DataFrame, before: Optional[Any] = None) -> pd.DataFrame:
        """Member days whose result was known before ``before`` (all known ones if None)."""
        rows = panel[panel["in_index"].astype(bool)]
        rows = rows.dropna(subset=[*self.features, self.result_col])
        rows = rows[rows[self.result_col] != 0.0]
        if before is not None:
            rows = rows[rows[self.known_col] < pd.Timestamp(before)]
        return rows

    def fit(self, panel: pd.DataFrame, before: Optional[Any] = None) -> _SharedModel:
        rows = self.training_rows(panel, before)
        if len(rows) < MIN_TRAIN_ROWS:
            raise ValueError(
                f"The shared model needs {MIN_TRAIN_ROWS} stock-days to train on, "
                f"found {len(rows)}."
            )
        y = (rows[self.result_col] > 0).astype(int).to_numpy()
        self.calibration = self._calibrate(rows, y)
        self.fitted_ = self._fit_raw(rows[self.features], y)
        self.columns_ = list(self.features)
        self.rows_ = len(rows)
        self.stocks_ = int(rows["symbol"].nunique())
        self.trained_to_ = rows["trade_date"].max()
        return self

    def _calibrate(self, rows: pd.DataFrame, y: np.ndarray) -> _Calibration:
        days = np.sort(rows["trade_date"].unique())
        held = min(CALIBRATION_SESSIONS, len(days) // 2)
        folds: list[tuple[np.ndarray, np.ndarray, float]] = []
        for fold in np.array_split(days[-held:], CALIBRATION_FOLDS):
            train = (rows[self.known_col] < fold[0]).to_numpy()
            test = rows["trade_date"].between(fold[0], fold[-1]).to_numpy()
            if train.sum() < MIN_TRAIN_ROWS // 2 or len(np.unique(y[train])) < 2:
                continue
            fitted = self._fit_raw(rows.loc[train, self.features], y[train])
            raw = self._raw(fitted, rows.loc[test, self.features])
            folds.append((raw, y[test], float(y[train].mean())))
        return _Calibration.learn(folds, float(y.mean()))

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Chance (0 to 1) for each row; NaN where an input is missing."""
        out = np.full(len(rows), np.nan)
        ok = rows[self.features].notna().all(axis=1).to_numpy()
        if ok.any():
            out[ok] = self.calibration.apply(self._raw(self.fitted_, rows.loc[ok, self.features]))
        return out


class NextDayModel(_SharedModel):
    """Chance that a stock closes higher in the next session."""

    features = NEXT_DAY_FEATURES
    result_col = "next_ret"
    known_col = "next_known"

    def _fit_raw(self, X: pd.DataFrame, y: np.ndarray) -> Any:
        return _xgb().fit(X, y)

    def _raw(self, fitted: Any, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(fitted.predict_proba(X)[:, 1], dtype=float)

    def reasons(self, rows: pd.DataFrame, top: int = 5) -> list[dict[str, float]]:
        """For each row, the inputs that moved its forecast most (positive pushes up)."""
        data = xgb.DMatrix(rows[self.features])
        pushes = self.fitted_.get_booster().predict(data, pred_contribs=True)[:, :-1]
        return _largest(np.asarray(pushes, dtype=float), self.features, top)


def _largest(pushes: np.ndarray, names: list[str], top: int) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for push in pushes:
        order = np.argsort(-np.abs(push))[:top]
        out.append({names[i]: round(float(push[i]), 4) for i in order})
    return out


class TenDayModel(_SharedModel):
    """Chance that a stock beats the middle KMI-30 stock over the next ten sessions.

    A straight-line model on ten ranks: how the stock stands today against the others in
    return, risk, volume and trend. More inputs and trees ordered the stocks no better in
    testing and lost more to trading costs.
    """

    features = RANK_FEATURES
    result_col = "excess"
    known_col = "fwd_known"

    def _fit_raw(self, X: pd.DataFrame, y: np.ndarray) -> Any:
        return LogisticRegression(C=0.01, max_iter=500).fit(self._scaled(X), y)

    @staticmethod
    def _scaled(X: pd.DataFrame) -> np.ndarray:
        # Ranks run evenly from -0.5 to 0.5; this gives them a spread of one.
        return X.to_numpy(dtype=float) * np.sqrt(12.0)

    def _raw(self, fitted: Any, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(fitted.predict_proba(self._scaled(X))[:, 1], dtype=float)

    def reasons(self, rows: pd.DataFrame, top: int = 5) -> list[dict[str, float]]:
        """For each row, the ranks that moved its forecast most (positive pushes up)."""
        pushes = self._scaled(rows[self.features]) * self.fitted_.coef_[0]
        return _largest(pushes, self.features, top)


# ---------------------------------------------------------------------------- storage


@dataclass
class SharedModelInfo:
    """What a saved model was trained on."""

    version: str
    trained_on: str  # date of training
    data_to: str  # newest session used
    stock_days: int
    stocks: int
    past_members: bool


@dataclass
class SharedModels:
    """Both trained models and what they were trained on."""

    next_day: NextDayModel
    ten_day: TenDayModel
    info: SharedModelInfo

    def save(self, storage_paths: dict[str, Path]) -> Path:
        folder = storage_paths["models"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / MODEL_FILE
        part = path.with_suffix(".part")
        joblib.dump(self, part)
        part.replace(path)
        path.with_suffix(".json").write_text(
            json.dumps(asdict(self.info), indent=2), encoding="utf-8"
        )
        return path


def train(panel: pd.DataFrame, today: Optional[datetime.date] = None) -> SharedModels:
    """Train both models on every known result in the panel."""
    next_day = NextDayModel()
    next_day.fit(panel)
    ten_day = TenDayModel()
    ten_day.fit(panel)
    info = SharedModelInfo(
        version=MODEL_VERSION,
        trained_on=(today or datetime.date.today()).isoformat(),
        data_to=str(next_day.trained_to_)[:10],
        stock_days=next_day.rows_,
        stocks=next_day.stocks_,
        past_members=bool((~panel["in_index"].astype(bool)).any()),
    )
    return SharedModels(next_day, ten_day, info)


def load(
    storage_paths: dict[str, Path], today: Optional[datetime.date] = None
) -> Optional[SharedModels]:
    """The saved models, or None when there are none, they are old or from older code."""
    path = storage_paths["models"] / MODEL_FILE
    if not path.exists():
        return None
    try:
        models = joblib.load(path)
    except Exception as exc:  # another library version, or a damaged file
        logger.warning(f"Saved shared model cannot be read, training again: {exc}")
        return None
    if not isinstance(models, SharedModels) or models.info.version != MODEL_VERSION:
        return None
    if (
        models.next_day.columns_ != NEXT_DAY_FEATURES
        or models.ten_day.columns_ != TEN_DAY_FEATURES
    ):
        return None  # trained on another set of inputs
    age = (today or datetime.date.today()) - datetime.date.fromisoformat(models.info.trained_on)
    return models if age.days <= MAX_MODEL_AGE_DAYS else None
