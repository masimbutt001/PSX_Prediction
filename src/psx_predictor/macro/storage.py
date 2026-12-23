"""Macroeconomic storage and point-in-time temporal alignment pipeline."""

import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from loguru import logger

from psx_predictor.config.loader import load_config
from psx_predictor.macro.market_collector import MarketMacroCollector
from psx_predictor.macro.sbp_collector import SBPMacroCollector
from psx_predictor.macro.schemas import MacroDataPoint, MacroIndicatorType
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories, get_storage_paths

# Daily market series fetched live; if any is missing the update is reported as incomplete.
MARKET_INDICATORS = (
    MacroIndicatorType.USD_PKR,
    MacroIndicatorType.BRENT_CRUDE,
    MacroIndicatorType.KSE_100,
)

# Series whose absence is only a warning: a missing index day must not fail the daily run.
OPTIONAL_MARKET_INDICATORS = (MacroIndicatorType.KSE_100,)

# With this many saved index closes the history is in place, and an update asks only for
# the days since INDEX_OVERLAP_DAYS before the newest one.
INDEX_HISTORY_MIN = 1000
INDEX_OVERLAP_DAYS = 10

# Series read whole from config/macro_rates.yaml on every update. The file is the full truth
# for them, so a saved row that is no longer in the file was corrected and must not stay.
TABLE_INDICATORS = (
    MacroIndicatorType.SBP_POLICY_RATE,
    MacroIndicatorType.KIBOR_6M,
    MacroIndicatorType.CPI_YOY,
    MacroIndicatorType.CPI_MOM,
)


@dataclass
class MacroUpdateSummary:
    """Summary of macroeconomic ingestion and daily feature generation."""

    total_raw_points_collected: int = 0
    indicators_updated: list[str] = field(default_factory=list)
    trading_sessions_covered: int = 0
    earliest_session: Optional[str] = None
    latest_session: Optional[str] = None
    daily_feature_records: int = 0
    latest_indicators: dict[str, float] = field(default_factory=dict)
    missing_indicators: list[str] = field(default_factory=list)

    @property
    def missing_required_indicators(self) -> list[str]:
        """Missing series that should fail the daily macro step."""
        optional = {ind.value for ind in OPTIONAL_MARKET_INDICATORS}
        return [ind for ind in self.missing_indicators if ind not in optional]

    @property
    def missing_optional_indicators(self) -> list[str]:
        """Missing series that are only reported as a warning."""
        optional = {ind.value for ind in OPTIONAL_MARKET_INDICATORS}
        return [ind for ind in self.missing_indicators if ind in optional]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MacroStorage:
    """Manages raw macro ingestion, zero-lookahead temporal alignment, and Parquet persistence."""

    def __init__(
        self,
        calendar: Optional[PSXMarketCalendar] = None,
        storage_paths: Optional[dict[str, Path]] = None,
    ) -> None:
        self.calendar = calendar or PSXMarketCalendar()

        if storage_paths is None:
            cfg = load_config()
            self.storage_paths = get_storage_paths(cfg.settings.data_dir)
        else:
            self.storage_paths = storage_paths

        ensure_directories(self.storage_paths["root"])
        self.raw_file = self.storage_paths["raw_macro"] / "macro_raw.parquet"
        self.processed_file = self.storage_paths["processed_macro"] / "macro_daily.parquet"

        self.sbp_collector = SBPMacroCollector()
        self.market_collector = MarketMacroCollector()

    def collect_all_raw(
        self,
        start_date: Optional[datetime.date] = None,
        end_date: Optional[datetime.date] = None,
    ) -> list[MacroDataPoint]:
        """Fetch and combine all SBP, PBS, and financial market macroeconomic series."""
        sbp_points = self.sbp_collector.fetch_all()
        market_points = self.market_collector.fetch_all(
            start_date=start_date,
            end_date=end_date,
            index_start=start_date or self._index_start(),
        )
        all_points = sbp_points + market_points
        logger.info(f"Collected total of {len(all_points)} macroeconomic observations.")
        return all_points

    def index_closes(self, indicator: MacroIndicatorType) -> pd.Series:
        """Saved closes of an index (KSE_100 or KMI_30) by date; empty when there are none."""
        if not self.raw_file.exists():
            return pd.Series(dtype=float)
        raw = read_parquet(self.raw_file)
        rows = raw[raw["indicator"] == indicator.value].drop_duplicates(
            "observation_date", keep="last"
        )
        days = pd.to_datetime(rows["observation_date"]).dt.date
        return pd.Series(rows["value"].astype(float).to_numpy(), index=days).sort_index()

    def _index_start(self) -> Optional[datetime.date]:
        """First day to ask the index source for; None for the whole history."""
        saved = [
            self.index_closes(ind)
            for ind in (MacroIndicatorType.KSE_100, MacroIndicatorType.KMI_30)
        ]
        if any(len(s) < INDEX_HISTORY_MIN for s in saved):
            return None
        newest: datetime.date = min(s.index[-1] for s in saved)
        return newest - datetime.timedelta(days=INDEX_OVERLAP_DAYS)

    def persist_raw(self, points: list[MacroDataPoint]) -> pd.DataFrame:
        """Persist raw macro points atomically, deduplicating on indicator & observation date."""
        new_df = pd.DataFrame([p.to_dict() for p in points])
        if self.raw_file.exists():
            existing = read_parquet(self.raw_file)
            fresh = set(new_df["indicator"]) if not new_df.empty else set()
            replaced = [i.value for i in TABLE_INDICATORS if i.value in fresh]
            existing = existing[~existing["indicator"].isin(replaced)]
            # USD/PKR quotes are filtered (see clean_fx_levels): a fresh fetch is the full
            # truth for its date range, so saved quotes it rejected must not come back.
            fx = MacroIndicatorType.USD_PKR.value
            if fx in fresh:
                new_fx_dates = new_df.loc[new_df["indicator"] == fx, "observation_date"]
                stale = (
                    (existing["indicator"] == fx)
                    & (existing["observation_date"] >= new_fx_dates.min())
                    & (existing["observation_date"] <= new_fx_dates.max())
                )
                existing = existing[~stale]
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["indicator", "observation_date", "public_release_date"], keep="last"
            )
        else:
            combined = new_df

        # Sort chronologically
        combined = combined.sort_values(
            by=["indicator", "public_release_date", "observation_date"]
        ).reset_index(drop=True)
        write_parquet_atomic(combined, self.raw_file)
        logger.info(f"Persisted {len(combined)} raw macro rows to {self.raw_file}")
        return combined

    def build_daily_features(
        self,
        raw_df: pd.DataFrame,
        trading_dates: list[datetime.date],
    ) -> pd.DataFrame:
        """Construct daily macroeconomic feature vectors with strictly ZERO lookahead bias.

        Look-Ahead Bias Prevention Rule:
        For every trading date D:
        A macro observation is eligible for session D ONLY IF:
        public_release_date <= D.
        Under no circumstances can an observation be used on dates prior to its public_release_date.

        Args:
            raw_df: DataFrame of raw macro observations.
            trading_dates: Chronological list of PSX trading days.

        Returns:
            DataFrame with one row per trading date and aligned macro features.
        """
        if raw_df.empty or not trading_dates:
            return pd.DataFrame()

        dates_str = [d.isoformat() for d in trading_dates]
        base_df = pd.DataFrame(
            {"session_date": dates_str, "_asof_dt": pd.to_datetime(dates_str)}
        ).sort_values("_asof_dt")

        features_df = base_df.copy()
        indicators = raw_df["indicator"].unique()

        for ind in indicators:
            ind_df = raw_df[raw_df["indicator"] == ind].copy()
            ind_df["_asof_dt"] = pd.to_datetime(ind_df["public_release_date"])
            ind_df = ind_df.sort_values("_asof_dt").drop_duplicates(
                subset=["_asof_dt"], keep="last"
            )
            ind_sub = ind_df[["_asof_dt", "value"]].copy()
            ind_sub.rename(columns={"value": ind}, inplace=True)

            # Retrospective point-in-time join (strictly public_release_date <= session_date)
            merged = pd.merge_asof(
                features_df[["_asof_dt"]],
                ind_sub,
                on="_asof_dt",
                direction="backward",
            )
            # Days before the first release stay empty: a later value was not known then.
            features_df[ind] = merged[ind].ffill()

        # Standard column renames. A series that was never collected stays empty (NaN)
        # rather than being filled with an invented constant.
        column_map = {
            "usd_pkr": MacroIndicatorType.USD_PKR.value,
            "sbp_policy_rate": MacroIndicatorType.SBP_POLICY_RATE.value,
            "kibor_6m": MacroIndicatorType.KIBOR_6M.value,
            "cpi_yoy": MacroIndicatorType.CPI_YOY.value,
            "brent_crude": MacroIndicatorType.BRENT_CRUDE.value,
            "kse100_index": MacroIndicatorType.KSE_100.value,
        }
        for out_col, indicator in column_map.items():
            if indicator in features_df.columns:
                features_df[out_col] = features_df[indicator].astype(float)
            else:
                logger.warning(f"No saved observations for {indicator}; '{out_col}' left empty.")
                features_df[out_col] = float("nan")

        # Compute daily percentage returns for continuous market series
        features_df["usd_pkr_return_1d"] = (
            features_df["usd_pkr"].pct_change(fill_method=None).fillna(0.0).round(5)
        )
        features_df["brent_return_1d"] = (
            features_df["brent_crude"].pct_change(fill_method=None).fillna(0.0).round(5)
        )
        features_df["kse100_return_1d"] = (
            features_df["kse100_index"].pct_change(fill_method=None).fillna(0.0).round(5)
        )

        # Clean output columns
        output_cols = [
            "session_date",
            "usd_pkr",
            "usd_pkr_return_1d",
            "sbp_policy_rate",
            "kibor_6m",
            "cpi_yoy",
            "brent_crude",
            "brent_return_1d",
            "kse100_index",
            "kse100_return_1d",
        ]
        return features_df[output_cols]

    def update(
        self,
        start_date: Optional[datetime.date] = None,
        end_date: Optional[datetime.date] = None,
        dry_run: bool = False,
    ) -> MacroUpdateSummary:
        """Run complete macro pipeline: ingest, persist, align, and generate daily features."""
        summary = MacroUpdateSummary()

        # 1. Collect raw observations
        points = self.collect_all_raw(start_date=start_date, end_date=end_date)
        summary.total_raw_points_collected = len(points)
        fresh = {p.indicator for p in points}
        summary.missing_indicators = [
            ind.value for ind in MARKET_INDICATORS if ind.value not in fresh
        ]
        if summary.missing_indicators:
            logger.warning(
                "No fresh observations for "
                f"{', '.join(summary.missing_indicators)}; previously saved values are kept."
            )
        if not points:
            logger.warning("No macroeconomic data points collected.")
            return summary

        # 2. Persist raw dataset
        if not dry_run:
            raw_df = self.persist_raw(points)
        else:
            raw_df = pd.DataFrame([p.to_dict() for p in points])

        summary.indicators_updated = sorted(list(raw_df["indicator"].unique()))

        # 3. Determine trading dates window from prices or calendar
        earliest_rel = raw_df["public_release_date"].min()
        start_dt = datetime.date.fromisoformat(earliest_rel[:10])
        end_dt = end_date or datetime.date.today()

        trading_days = self.calendar.get_trading_days_between(start_dt, end_dt)
        if not trading_days:
            trading_days = [start_dt]

        # 4. Construct point-in-time daily features
        daily_features = self.build_daily_features(raw_df=raw_df, trading_dates=trading_days)
        summary.daily_feature_records = len(daily_features)
        summary.trading_sessions_covered = len(trading_days)

        if not daily_features.empty:
            summary.earliest_session = str(daily_features["session_date"].min())
            summary.latest_session = str(daily_features["session_date"].max())
            latest_row = daily_features.iloc[-1]
            summary.latest_indicators = {
                "USD/PKR": round(float(latest_row["usd_pkr"]), 2),
                "SBP Policy Rate (%)": round(float(latest_row["sbp_policy_rate"]), 2),
                "6M KIBOR (%)": round(float(latest_row["kibor_6m"]), 2),
                "CPI YoY (%)": round(float(latest_row["cpi_yoy"]), 2),
                "Brent Crude ($/bbl)": round(float(latest_row["brent_crude"]), 2),
                "KSE-100 Index": round(float(latest_row["kse100_index"]), 2),
            }

        # 5. Persist daily features table atomically
        if not dry_run and not daily_features.empty:
            write_parquet_atomic(daily_features, self.processed_file)
            logger.info(f"Persisted {len(daily_features)} macro records to {self.processed_file}")

        return summary
