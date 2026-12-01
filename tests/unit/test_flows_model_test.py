"""Walk-forward test of the flow features as model inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from psx_predictor.flows import model_test as mt


def _prices(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame(
        {
            "trade_date": dates.date,
            "symbol": "TEST",
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000, 5_000, n).astype(float),
        }
    )


def _futures(dates: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(
        {
            "fut_share": 0.2,
            "fut_share_rel": 1.0,
            "basis": 0.007,
            "basis_z": np.linspace(-1, 1, len(dates)),
        },
        index=pd.Index(dates.date, name="trade_date"),
    )
    return f


def test_flow_features_columns_and_alignment() -> None:
    prices = _prices()
    dates = pd.to_datetime(prices["trade_date"])
    flows = mt.flow_features(prices, _futures(pd.DatetimeIndex(dates[-30:])))
    assert list(flows.columns) == mt.SMART_MONEY_FEATURES + mt.FUTURES_FEATURES
    # Smart money needs 40 sessions of warm-up; futures only on the last 30 days.
    assert flows["sm_score"].notna().sum() > 0
    assert flows["fut_basis_z"].notna().sum() == 30
    assert flows.loc[dates.iloc[-1], "fut_basis_z"] == 1.0


def test_flow_features_without_futures_are_missing() -> None:
    flows = mt.flow_features(_prices(), None)
    assert flows[mt.FUTURES_FEATURES].isna().all().all()


def test_features_use_no_future_prices() -> None:
    """Changing a later close must not change any earlier session's features."""
    prices = _prices()
    base = mt.flow_features(prices, None)
    bumped = prices.copy()
    bumped.loc[bumped.index[-1], ["close", "high", "low"]] *= 1.2
    after = mt.flow_features(bumped, None)
    pd.testing.assert_frame_equal(base.iloc[:-1], after.iloc[:-1])


def test_with_flow_features_matches_by_date() -> None:
    tech = pd.DataFrame({"trade_date": pd.bdate_range("2024-01-01", periods=3).date, "x": 1.0})
    flows = pd.DataFrame(
        {c: [1.0, 2.0] for c in mt.SMART_MONEY_FEATURES + mt.FUTURES_FEATURES},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
    )
    out = mt.with_flow_features(tech, flows)
    assert np.isnan(out["sm_score"].iloc[0])
    assert out["sm_score"].tolist()[1:] == [1.0, 2.0]


class _Mean:
    """Tiny model: predicts the training up-rate, and records its training size."""

    sizes: list[int] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_Mean":
        self.p = float(np.mean(y))
        _Mean.sizes.append(len(X))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def test_walk_forward_trains_only_on_earlier_sessions() -> None:
    n = 100
    dates = pd.bdate_range("2024-01-01", periods=n)
    df = pd.DataFrame(
        {
            "trade_date": dates.date,
            "f": np.arange(n, dtype=float),
            mt.TARGET: (np.arange(n) % 2).astype(float),
        }
    )
    for c in mt.SMART_MONEY_FEATURES + mt.FUTURES_FEATURES:
        df[c] = np.nan
    _Mean.sizes = []
    preds = mt.walk_forward(df, ["f"], dates[60], step=20, min_train=10, model_factory=_Mean)
    # 3 variants x 40 test sessions; every block is fit on the sessions before it only.
    assert len(preds) == 3 * 40
    assert sorted(set(_Mean.sizes)) == [60, 80]
    assert preds["date"].min() == dates[60]


def test_score_and_summarise() -> None:
    preds = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"] * 2),
            "variant": ["Price only"] * 2 + ["+ Smart money"] * 2,
            "up_prob": [0.6, 0.4, 0.9, 0.1],
            "actual": [1.0, 0.0, 1.0, 0.0],
            "symbol": "TEST",
        }
    )
    s = mt.score(preds[preds["variant"] == "Price only"])
    assert s["hit_rate"] == 1.0
    assert round(s["brier"], 4) == 0.16
    assert s["buy_signals"] == 1 and s["sell_signals"] == 1
    res = mt.summarise(preds)
    better = res.loc[res["variant"] == "+ Smart money", "stocks_better_brier"].iloc[0]
    assert better == "1/1"
