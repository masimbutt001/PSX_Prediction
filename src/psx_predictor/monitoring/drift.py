"""Feature distribution drift detection using Population Stability Index (PSI) and KS-test.

A stock's indicators always look different from one quarter to the next: over 60 sessions
about 70% of them pass the textbook PSI limit of 0.25 at any time. So for a stock each
feature is compared with how much the same feature usually shifts for that stock, and
only an unusually large shift counts as drift.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from psx_predictor.config.loader import load_config
from psx_predictor.models.split import SCALE_FREE_FEATURES
from psx_predictor.storage.parquet_io import read_parquet
from psx_predictor.storage.paths import ensure_directories

PSI_WARNING = 0.10
PSI_ALERT = 0.25
# Share of features that must be in ALERT before the whole stock is. In the 2021-2026
# KMI-30 history about 1 stock in 18 passes the first at any time and 1 in 9 the second.
ALERT_SHARE = 0.25
WARNING_SHARE = 0.15
MIN_PAST_WINDOWS = 4


class DriftStatus(str, Enum):
    """How far recent feature values are from the reference period."""

    STABLE = "STABLE"
    WARNING = "WARNING"
    ALERT = "ALERT"
    NOT_CHECKED = "NOT_CHECKED"  # no feature file, or too little history to compare


def compute_psi(
    reference: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) measuring distributional shift.

    Formula:
        PSI = sum_{k=1}^K (Actual_k - Expected_k) * ln(Actual_k / Expected_k)

    Thresholds:
        - PSI < 0.10: Insignificant change (STABLE)
        - 0.10 <= PSI < 0.25: Moderate change (WARNING)
        - PSI >= 0.25: Significant change (ALERT)

    Args:
        reference: Baseline reference distribution (e.g., training sample).
        actual: Current target distribution (e.g., live inference window).
        num_bins: Number of quantile bins (default 10).
        epsilon: Small positive constant to avoid division by zero or log(0).

    Returns:
        Non-negative PSI floating point scalar.
    """
    ref = np.asarray(reference, dtype=float)
    act = np.asarray(actual, dtype=float)

    # Filter out NaNs and infs
    clean_ref = ref[np.isfinite(ref)]
    clean_act = act[np.isfinite(act)]

    if len(clean_ref) == 0 or len(clean_act) == 0:
        return 0.0

    # If reference has almost zero variance, return 0.0
    if np.isclose(np.var(clean_ref), 0.0):
        return 0.0

    # Determine quantile bin edges from reference distribution
    percentiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(clean_ref, percentiles)

    # Expand bounds to cover entire support
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Handle duplicates in bin edges for low-cardinality discrete data
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        return 0.0

    # Count observed samples per bin
    ref_counts, _ = np.histogram(clean_ref, bins=bin_edges)
    act_counts, _ = np.histogram(clean_act, bins=bin_edges)

    # Compute empirical proportions
    ref_pct = ref_counts / len(clean_ref)
    act_pct = act_counts / len(clean_act)

    # Add epsilon smoothing and re-normalize
    ref_pct = np.clip(ref_pct, epsilon, 1.0)
    act_pct = np.clip(act_pct, epsilon, 1.0)

    ref_pct = ref_pct / np.sum(ref_pct)
    act_pct = act_pct / np.sum(act_pct)

    # Compute PSI sum
    psi = np.sum((act_pct - ref_pct) * np.log(act_pct / ref_pct))
    return float(max(0.0, psi))


def compute_ks_drift(
    reference: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Perform two-sample Kolmogorov-Smirnov test between reference and target arrays.

    Args:
        reference: Reference baseline array.
        actual: Target sample array.

    Returns:
        Tuple of (ks_statistic, p_value).
    """
    ref = np.asarray(reference, dtype=float)
    act = np.asarray(actual, dtype=float)

    clean_ref = ref[np.isfinite(ref)]
    clean_act = act[np.isfinite(act)]

    if len(clean_ref) == 0 or len(clean_act) == 0:
        return 0.0, 1.0

    res = ks_2samp(clean_ref, clean_act)
    return float(res.statistic), float(res.pvalue)


@dataclass
class FeatureDriftResult:
    """Statistical drift evaluation for an individual predictive feature."""

    feature_name: str
    psi: float
    ks_stat: float
    ks_p_value: float
    status: DriftStatus
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        """Convert result to serializable dictionary."""
        return {
            "feature_name": self.feature_name,
            "psi": round(self.psi, 4),
            "ks_stat": round(self.ks_stat, 4),
            "ks_p_value": round(self.ks_p_value, 4),
            "status": self.status.value,
            "recommendation": self.recommendation,
        }


@dataclass
class DriftSummary:
    """Consolidated summary of feature drift across an entire dataset or symbol."""

    total_features: int
    stable_features: int
    warning_features: int
    alert_features: int
    overall_status: DriftStatus
    retraining_recommended: bool
    top_drifting: list[FeatureDriftResult] = field(default_factory=list)
    feature_results: dict[str, FeatureDriftResult] = field(default_factory=dict)
    note: str = ""

    @classmethod
    def not_checked(cls, note: str) -> "DriftSummary":
        """A summary that says the check could not be done, and why."""
        return cls(0, 0, 0, 0, DriftStatus.NOT_CHECKED, False, note=note)

    def to_dict(self) -> dict[str, Any]:
        """Convert drift summary to serializable dictionary."""
        return {
            "total_features": self.total_features,
            "stable_features": self.stable_features,
            "warning_features": self.warning_features,
            "alert_features": self.alert_features,
            "overall_status": self.overall_status.value,
            "retraining_recommended": self.retraining_recommended,
            "top_drifting": [r.to_dict() for r in self.top_drifting],
            "note": self.note,
        }


class FeatureDriftDetector:
    """Analyzes distributional divergence between training baseline and recent market sessions."""

    def __init__(self, storage_paths: Optional[dict[str, Path]] = None) -> None:
        if storage_paths is None:
            config = load_config()
            self.storage_paths = ensure_directories(config.settings.data_dir)
        else:
            self.storage_paths = storage_paths

    def evaluate_features(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_columns: Optional[list[str]] = None,
        num_bins: int = 10,
        usual_psi: Optional[dict[str, tuple[float, float]]] = None,
    ) -> DriftSummary:
        """Evaluate PSI and KS drift across multiple numeric feature columns.

        Args:
            reference_df: Historical training baseline dataframe.
            current_df: Recent production or test window dataframe.
            feature_columns: Specific columns to check. If None, all numeric columns used.
            num_bins: Quantile bins for PSI.
            usual_psi: Per feature, the (high, highest) PSI seen in earlier periods. A
                shift counts as a warning above the first and as an alert above the second,
                and never below the fixed limits.

        Returns:
            DriftSummary with per-feature statistics and overall retraining recommendation.
        """
        if feature_columns is None:
            # Exclude non-feature or date columns
            exclude_cols = {
                "trade_date",
                "date",
                "symbol",
                "target",
                "target_date",
                "target_direction",
                "target_return",
            }
            num_cols = [
                c
                for c in reference_df.select_dtypes(include=[np.number]).columns
                if c not in exclude_cols
            ]
            # Must also exist in current_df
            feature_columns = [c for c in num_cols if c in current_df.columns]

        if not feature_columns:
            return DriftSummary.not_checked("No numeric features to compare.")

        results: dict[str, FeatureDriftResult] = {}
        stable_count = 0
        warning_count = 0
        alert_count = 0

        for col in feature_columns:
            ref_vals = reference_df[col].dropna().to_numpy()
            cur_vals = current_df[col].dropna().to_numpy()

            if len(ref_vals) < 10 or len(cur_vals) < 5:
                # Insufficient data
                continue

            psi = compute_psi(ref_vals, cur_vals, num_bins=num_bins)
            ks_stat, ks_p = compute_ks_drift(ref_vals, cur_vals)

            high, highest = (usual_psi or {}).get(col, (0.0, 0.0))
            if psi >= PSI_ALERT and psi > highest:
                status = DriftStatus.ALERT
                rec = "Larger shift than usual."
                alert_count += 1
            elif psi >= PSI_WARNING and psi > high:
                status = DriftStatus.WARNING
                rec = "Shifted more than it normally does."
                warning_count += 1
            else:
                status = DriftStatus.STABLE
                rec = "Within its usual range."
                stable_count += 1

            results[col] = FeatureDriftResult(
                feature_name=col,
                psi=psi,
                ks_stat=ks_stat,
                ks_p_value=ks_p,
                status=status,
                recommendation=rec,
            )

        total_tested = stable_count + warning_count + alert_count
        if total_tested == 0:
            return DriftSummary.not_checked("Too few values to compare.")
        # One odd feature is not a changed market, so the overall status looks at the share.
        alert_share = alert_count / total_tested
        overall_status = DriftStatus.STABLE
        if alert_share >= ALERT_SHARE:
            overall_status = DriftStatus.ALERT
        elif alert_share >= WARNING_SHARE:
            overall_status = DriftStatus.WARNING
        retrain_rec = overall_status == DriftStatus.ALERT

        # Most unusual first, then by size of the shift
        rank = {DriftStatus.ALERT: 0, DriftStatus.WARNING: 1}
        top_drifting = sorted(results.values(), key=lambda r: (rank.get(r.status, 2), -r.psi))[:10]

        return DriftSummary(
            total_features=total_tested,
            stable_features=stable_count,
            warning_features=warning_count,
            alert_features=alert_count,
            overall_status=overall_status,
            retraining_recommended=retrain_rec,
            top_drifting=top_drifting,
            feature_results=results,
        )

    def evaluate_symbol_drift(
        self,
        symbol: str,
        recent_sessions: int = 60,
        reference_sessions: int = 250,
    ) -> DriftSummary:
        """Compare a stock's recent features with the period before them.

        Only the scale-free model inputs are used: moving averages and other rupee values
        shift whenever the price does. The size of each shift is judged against the same
        comparison made for earlier periods of this stock.

        Args:
            symbol: Ticker symbol (e.g. 'OGDC').
            recent_sessions: Number of trailing sessions to check.
            reference_sessions: Number of sessions before them to compare with.

        Returns:
            DriftSummary for the symbol; NOT_CHECKED when there is nothing to compare.
        """
        target_file = self._feature_file(symbol)
        if target_file is None:
            return DriftSummary.not_checked(f"No feature file for {symbol}.")

        df = read_parquet(target_file)
        if "trade_date" in df.columns:
            df = df.sort_values("trade_date").reset_index(drop=True)
        columns = [c for c in SCALE_FREE_FEATURES if c in df.columns]
        span = recent_sessions + reference_sessions
        ends = range(len(df) - recent_sessions, span - 1, -recent_sessions)
        if not columns or len(df) < span or len(ends) < MIN_PAST_WINDOWS:
            return DriftSummary.not_checked(
                f"{symbol} has {len(df)} sessions of features; "
                f"{span + MIN_PAST_WINDOWS * recent_sessions} are needed."
            )

        def windows(end: int) -> tuple[pd.DataFrame, pd.DataFrame]:
            start = end - recent_sessions
            return df.iloc[start - reference_sessions : start], df.iloc[start:end]

        past: dict[str, list[float]] = {c: [] for c in columns}
        for end in ends:
            reference, current = windows(end)
            for c in columns:
                if reference[c].notna().sum() >= 10 and current[c].notna().sum() >= 5:
                    past[c].append(compute_psi(reference[c], current[c]))
        usual = {
            c: (float(np.quantile(v, 0.9)), max(v))
            for c, v in past.items()
            if len(v) >= MIN_PAST_WINDOWS
        }
        reference, current = windows(len(df))
        return self.evaluate_features(
            reference, current, feature_columns=[c for c in columns if c in usual], usual_psi=usual
        )

    def _feature_file(self, symbol: str) -> Optional[Path]:
        """The combined feature file of a stock, or its technical one."""
        features = self.storage_paths["root"] / "features"
        candidates = (
            self.storage_paths.get("features_combined", features / "combined")
            / f"{symbol}_combined.parquet",
            self.storage_paths.get("features_technical", features / "technical")
            / f"{symbol}_tech_features.parquet",
        )
        return next((p for p in candidates if p.exists()), None)
