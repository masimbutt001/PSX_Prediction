"""Would smart money and futures footprints make the next-day model better?

A walk-forward test, one stock at a time, of the live model (XGBoost on the technical
features) against the same model with extra "who is trading" features:

- ``Price only``: the technical features the live model uses today.
- ``+ Smart money``: plus the smart money score and its parts (money flow, volume flow,
  heavy-volume days, divergence) and relative volume.
- ``+ Smart money + futures``: plus futures share of volume, its ratio to usual, the
  basis and its z-score.

Every feature for session T is built from data up to T's close, the same as the
technical features, and the target is the direction from T to T+1. All variants see
the same rows: the model is refit every ``step`` sessions on everything before the test
block (expanding window), so no test session is ever in its own training data.
Futures data only exists from 2022-09-01; before that those columns are missing, which
XGBoost handles natively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

SMART_MONEY_FEATURES = [
    "sm_score",
    "sm_money_flow",
    "sm_volume_flow",
    "sm_heavy_days",
    "sm_divergence",
    "sm_rel_volume",
]
FUTURES_FEATURES = ["fut_share", "fut_share_rel", "fut_basis", "fut_basis_z"]
TARGET = "target_next_day_dir"
BUY, SELL = 0.52, 0.48  # the live signal thresholds (predictions/predictor.py)


def _dates(values: Iterable[Any]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(values))).normalize()


def flow_features(
    prices: pd.DataFrame, futures_frame: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Smart money and futures features per session, indexed by normalised date."""
    from psx_predictor.quant.smart_money import smart_money_frame

    sm = smart_money_frame(prices)
    out = pd.DataFrame(index=_dates(sm.index) if not sm.empty else pd.DatetimeIndex([]))
    if not sm.empty:
        out["sm_score"] = sm["score"].to_numpy()
        out["sm_money_flow"] = sm["c_money_flow"].to_numpy()
        out["sm_volume_flow"] = sm["c_volume_flow"].to_numpy()
        out["sm_heavy_days"] = sm["c_heavy_days"].to_numpy()
        out["sm_divergence"] = sm["c_divergence"].to_numpy()
        out["sm_rel_volume"] = sm["rel_volume"].to_numpy()
    if futures_frame is not None and not futures_frame.empty:
        f = futures_frame[["fut_share", "fut_share_rel", "basis", "basis_z"]].copy()
        f.index = _dates(f.index)
        f = f[~f.index.duplicated(keep="last")]
        f = f.rename(columns={"basis": "fut_basis", "basis_z": "fut_basis_z"})
        out = out.join(f, how="outer")
    for col in SMART_MONEY_FEATURES + FUTURES_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[SMART_MONEY_FEATURES + FUTURES_FEATURES].sort_index()


def with_flow_features(tech: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    """Technical feature rows with the flow features of the same session added."""
    df = tech.copy()
    key = _dates(df["trade_date"])
    joined = flows.reindex(key)
    for col in flows.columns:
        df[col] = joined[col].to_numpy()
    return df


@dataclass(frozen=True)
class Variant:
    name: str
    columns: list[str]


def variants(tech_columns: list[str]) -> list[Variant]:
    return [
        Variant("Price only", tech_columns),
        Variant("+ Smart money", tech_columns + SMART_MONEY_FEATURES),
        Variant("+ Smart money + futures", tech_columns + SMART_MONEY_FEATURES + FUTURES_FEATURES),
    ]


def walk_forward(
    df: pd.DataFrame,
    tech_columns: list[str],
    test_start: pd.Timestamp,
    step: int = 20,
    min_train: int = 250,
    model_factory: Any = None,
) -> pd.DataFrame:
    """Out-of-sample up-probabilities of each variant for every session from `test_start`.

    Returns one row per (session, variant): date, variant, up_prob, actual.
    """
    if model_factory is None:
        from psx_predictor.models.trees import XGBoostBaseline

        model_factory = XGBoostBaseline
    d = df.dropna(subset=[TARGET] + tech_columns).copy()
    d["_date"] = _dates(d["trade_date"])
    d = d.sort_values("_date").reset_index(drop=True)
    test_idx = np.flatnonzero(d["_date"].to_numpy() >= np.datetime64(test_start))
    if len(test_idx) == 0:
        return pd.DataFrame()
    first = max(int(test_idx[0]), min_train)
    rows = []
    for v in variants(tech_columns):
        for start in range(first, len(d), step):
            end = min(start + step, len(d))
            train = d.iloc[:start]
            test = d.iloc[start:end]
            y = train[TARGET].to_numpy()
            if len(np.unique(y)) < 2:
                continue
            model = model_factory()
            model.fit(train[v.columns], y)
            proba = model.predict_proba(test[v.columns])
            up = proba[:, 1] if proba.shape[1] >= 2 else proba[:, 0]
            rows.append(
                pd.DataFrame(
                    {
                        "date": test["_date"].to_numpy(),
                        "variant": v.name,
                        "up_prob": up,
                        "actual": test[TARGET].to_numpy(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _auc(p: np.ndarray, y: np.ndarray) -> Optional[float]:
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return None
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def score(preds: pd.DataFrame) -> dict[str, Any]:
    """Hit rate, Brier score, AUC and BUY/SELL signal accuracy of a set of predictions."""
    p = preds["up_prob"].to_numpy(dtype=float)
    y = preds["actual"].to_numpy(dtype=float)
    buy, sell = p >= BUY, p <= SELL
    return {
        "sessions": len(p),
        "hit_rate": float(((p >= 0.5) == (y == 1)).mean()) if len(p) else None,
        "brier": float(((p - y) ** 2).mean()) if len(p) else None,
        "auc": _auc(p, y),
        "buy_signals": int(buy.sum()),
        "buy_hit": float((y[buy] == 1).mean()) if buy.any() else None,
        "sell_signals": int(sell.sum()),
        "sell_hit": float((y[sell] == 0).mean()) if sell.any() else None,
    }


def summarise(preds: pd.DataFrame, split_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Pooled scores per period (early/later/all) and variant, plus how many stocks gained."""
    if preds.empty:
        return pd.DataFrame()
    periods = {"All": preds}
    if split_date is not None:
        periods = {
            "Early": preds[preds["date"] < split_date],
            "Later": preds[preds["date"] >= split_date],
            "All": preds,
        }
    rows = []
    for period, df in periods.items():
        if df.empty:
            continue
        base_by_stock = {
            s: score(g)["brier"] for s, g in df[df["variant"] == "Price only"].groupby("symbol")
        }
        for name, g in df.groupby("variant", sort=False):
            row = {"period": period, "variant": name, **score(g)}
            if name != "Price only":
                better = sum(
                    1
                    for s, gs in g.groupby("symbol")
                    if s in base_by_stock and score(gs)["brier"] < base_by_stock[s]
                )
                row["stocks_better_brier"] = f"{better}/{g['symbol'].nunique()}"
            else:
                row["stocks_better_brier"] = "-"
            rows.append(row)
    return pd.DataFrame(rows)
