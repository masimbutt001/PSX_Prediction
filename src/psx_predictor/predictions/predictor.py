"""Live prediction generator forecasting upcoming sessions and logging to registry."""

import datetime
import json
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from psx_predictor.config.loader import load_config
from psx_predictor.models.base import BaseModel
from psx_predictor.models.linear import LogisticRegressionBaseline
from psx_predictor.models.shared import MODEL_NAME, MODEL_VERSION
from psx_predictor.models.split import DEFAULT_TECHNICAL_FEATURES
from psx_predictor.models.trees import RandomForestBaseline, XGBoostBaseline
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.predictions.registry import PredictionRecord, PredictionRegistry
from psx_predictor.predictions.shared_live import SharedForecaster
from psx_predictor.research.features import (
    RESEARCH_FEATURE_COLUMNS,
    build_research_features,
    research_context_for_date,
)
from psx_predictor.research.store import ResearchStore
from psx_predictor.storage.parquet_io import read_parquet
from psx_predictor.storage.paths import ensure_directories

NEXT_DAY_TARGET = "target_next_day_dir"
# At or above the first a forecast is a BUY, at or below the second a SELL.
BUY_FROM = 0.52
SELL_TO = 0.48


def signal_of(up_probability: float) -> str:
    """BUY, SELL or HOLD for a chance of closing higher."""
    if up_probability >= BUY_FROM:
        return "BUY"
    return "SELL" if up_probability <= SELL_TO else "HOLD"


class LivePredictor:
    """Generates out-of-sample forward forecasts for the upcoming trading session.

    The default is one model for all followed stocks (`models.shared`). A stock's own model is
    used when the shared one cannot be trained yet or lacks an input for this stock.
    """

    def __init__(
        self,
        storage_paths: Optional[dict[str, Path]] = None,
        symbols: Optional[list[str]] = None,
    ) -> None:
        if storage_paths is None:
            config = load_config()
            self.storage_paths = ensure_directories(config.settings.data_dir)
        else:
            self.storage_paths = storage_paths

        self.registry = PredictionRegistry(storage_paths=self.storage_paths)
        self.calendar = PSXMarketCalendar()
        followed = symbols or [s.symbol for s in load_config().get_enabled_stocks()]
        self.shared = SharedForecaster(self.storage_paths, followed)

    def _next_business_day(self, current_date: datetime.date) -> datetime.date:
        """Next PSX trading session after the given date, skipping weekends and PSX holidays."""
        return self.calendar.next_trading_day(current_date)

    def generate_prediction(
        self,
        symbol: str,
        model_name: str = "shared",
        target_col: str = NEXT_DAY_TARGET,
        log_to_registry: bool = True,
        use_research: bool = True,
    ) -> PredictionRecord:
        """Generate prediction for the next trading session and register it.

        Args:
            symbol: Ticker symbol (e.g. 'OGDC').
            model_name: 'shared' (one model for all stocks), or a model of this stock alone:
                'xgboost', 'random_forest' or 'logistic'.
            target_col: Prediction target column name.
            log_to_registry: Whether to persist the forecast in predictions.parquet.
            use_research: Attach the research snapshot when research files exist for the
                symbol; a model of the stock alone also reads it as inputs.

        Returns:
            Constructed and logged PredictionRecord.
        """
        clean_sym = symbol.upper().strip()
        feat_path = self.storage_paths["features_technical"] / f"{clean_sym}_tech_features.parquet"
        if not feat_path.exists():
            raise FileNotFoundError(
                f"Features dataset not found for '{clean_sym}' at: {feat_path}. "
                f"Please run 'psx features build --with-targets --symbols {clean_sym}' first."
            )

        df = read_parquet(feat_path).reset_index(drop=True)
        feature_cols = [c for c in DEFAULT_TECHNICAL_FEATURES if c in df.columns]

        reports = (
            ResearchStore(storage_paths=self.storage_paths).load_reports(clean_sym)
            if use_research
            else []
        )
        if reports:
            research_df = build_research_features(df["trade_date"], reports)
            for col in RESEARCH_FEATURE_COLUMNS:
                df[col] = research_df[col].to_numpy()
            feature_cols = feature_cols + RESEARCH_FEATURE_COLUMNS

        # The last row represents contemporaneous session T (where target T+1 is NaN)
        last_row = df.iloc[-1]
        last_date = last_row["trade_date"]
        if isinstance(last_date, str):
            last_dt = datetime.date.fromisoformat(last_date)
        elif isinstance(last_date, pd.Timestamp):
            last_dt = last_date.date()
        else:
            last_dt = last_date

        target_date = self._next_business_day(last_dt)

        name = model_name.lower().strip()
        forecast = None
        if name == "shared" and target_col == NEXT_DAY_TARGET:
            forecast = self.shared.next_day(clean_sym)
            if forecast is None or forecast.session != last_dt:
                logger.warning(f"[{clean_sym}] No shared forecast, using the stock's own model.")
                forecast = None
        if forecast is not None:
            up_prob, drivers = forecast.chance, forecast.reasons
            resolved_name, version = MODEL_NAME, MODEL_VERSION
        else:
            own = "xgboost" if name == "shared" else name
            up_prob, drivers, resolved_name = self._own_model(
                clean_sym, own, df, feature_cols, target_col
            )
            version = "1.0.0"

        signal = signal_of(up_prob)
        confidence = float(abs(up_prob - 0.5) * 2.0)

        research_context: dict[str, object] = {}
        if reports:
            research_context = research_context_for_date(reports, last_dt)
            outlook = research_context.get("outlook_short_term")
            if isinstance(outlook, (int, float)) and signal != "HOLD" and outlook != 0:
                research_context["agrees_with_model"] = (outlook > 0) == (signal == "BUY")

        record = PredictionRecord(
            symbol=clean_sym,
            target_date=str(target_date),
            model_name=resolved_name,
            model_version=version,
            up_probability=round(up_prob, 4),
            expected_return=None,
            signal=signal,
            confidence=round(confidence, 4),
            feature_version=version,
            drivers_json=json.dumps(drivers),
            research_json=json.dumps(research_context),
        )

        if log_to_registry:
            self.registry.log_prediction(record)
            logger.info(
                f"[{clean_sym}] Logged prediction {record.prediction_id} "
                f"to registry for {record.target_date}"
            )

        return record

    @staticmethod
    def _own_model(
        symbol: str, model_name: str, df: pd.DataFrame, feature_cols: list[str], target_col: str
    ) -> tuple[float, dict[str, float], str]:
        """Train on this stock's history only; (chance of UP, most used inputs, name)."""
        model: BaseModel
        if model_name in ("xgboost", "xgb"):
            model, resolved = XGBoostBaseline(), "XGBoost"
        elif model_name in ("random_forest", "rf"):
            model, resolved = RandomForestBaseline(), "Random Forest"
        elif model_name in ("logistic", "linear"):
            model, resolved = LogisticRegressionBaseline(), "Logistic Regression (L2)"
        else:
            raise ValueError(
                f"Unsupported model '{model_name}'. "
                "Choose 'shared', 'xgboost', 'random_forest', or 'logistic'."
            )
        train = df.dropna(subset=[*feature_cols, target_col]).reset_index(drop=True)
        logger.info(f"[{symbol}] Fitting {resolved} on {len(train)} historical sessions...")
        model.fit(train[feature_cols], train[target_col])
        proba = model.predict_proba(pd.DataFrame([df.iloc[-1][feature_cols]]))
        up_prob = float(proba[0, 1]) if proba.shape[1] >= 2 else float(proba[0, 0])
        drivers: dict[str, float] = {}
        if hasattr(model, "get_feature_importances"):
            try:
                used = model.get_feature_importances()
                drivers = {k: round(v, 4) for k, v in list(used.items())[:5]}
            except Exception:
                drivers = {}
        return up_prob, drivers, resolved
