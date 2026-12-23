"""Test the shared models the way they would have been used.

The test walks forward one quarter at a time: train on everything known before the quarter,
forecast the quarter, move on. Each stock only counts on days it was in KMI-30, and the
ten-day test pays trading costs. The next-day model is compared with the one-model-per-stock
method on the same stock-days, and with the simplest rule of always making the same call.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from psx_predictor.backtesting.simulator import TransactionCostModel
from psx_predictor.models.shared import HORIZON, NextDayModel, TenDayModel
from psx_predictor.models.split import DEFAULT_TECHNICAL_FEATURES
from psx_predictor.models.trees import XGBoostBaseline
from psx_predictor.predictions.track_record import _day_t
from psx_predictor.storage.parquet_io import read_parquet

BUY_FROM = 0.52
SELL_TO = 0.48
TOP_STOCKS = 5
# A ten-day call is only made for a stock at least this likely to beat the middle stock.
# In the July 2023 to December 2024 trial, higher bars did not pick better stocks.
STRONG_FROM = 0.53


def quarters(start: Any, end: Any) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Quarter starts from ``start`` until ``end`` (the last one may be shorter)."""
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    edges = [first, *pd.date_range(first + pd.Timedelta(days=1), last, freq="QS"), last]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True) if a < b]


def walk_forward(
    panel: pd.DataFrame,
    start: Any,
    end: Any,
    storage_paths: Optional[dict[str, Path]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """Forecasts for every member stock-day from ``start`` to ``end``.

    Columns ``next_day`` and ``ten_day`` hold the shared models' chances. With
    ``storage_paths``, ``per_stock`` holds those of one model per stock.
    """
    out: list[pd.DataFrame] = []
    for begin, stop in quarters(start, end):
        if progress:
            progress(f"{begin:%b %Y}")
        now = panel[
            panel["in_index"].astype(bool)
            & (panel["trade_date"] >= begin)
            & (panel["trade_date"] < stop)
        ]
        if now.empty:
            continue
        part = now[
            ["symbol", "trade_date", "next_ret", "fwd_ret", "excess", "trade_ret"]
        ].copy()
        part["next_day"] = NextDayModel().fit(panel, begin).predict(now)
        part["ten_day"] = TenDayModel().fit(panel, begin).predict(now)
        if storage_paths is not None:
            part["per_stock"] = _per_stock(storage_paths, now, begin)
        out.append(part)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _per_stock(
    storage_paths: dict[str, Path], now: pd.DataFrame, begin: pd.Timestamp
) -> np.ndarray:
    """The method used before: a separate XGBoost for each stock on its own history."""
    chances = pd.Series(np.nan, index=now.index)
    for sym, rows in now.groupby("symbol"):
        path = storage_paths["features_technical"] / f"{sym}_tech_features.parquet"
        df = read_parquet(path)
        df = df.assign(trade_date=pd.to_datetime(df["trade_date"])).sort_values("trade_date")
        cols = [c for c in DEFAULT_TECHNICAL_FEATURES if c in df.columns]
        known = df["trade_date"].shift(-1) < begin
        past = df[known].dropna(subset=[*cols, "target_next_day_dir"])
        if len(past) < 200:
            continue
        model = XGBoostBaseline().fit(past[cols], past["target_next_day_dir"])
        today = df.set_index("trade_date").reindex(rows["trade_date"])[cols]
        ok = today.notna().all(axis=1).to_numpy()
        if ok.any():
            chances.loc[rows.index[ok]] = model.predict_proba(today[ok])[:, 1]
    return chances.to_numpy()


@dataclass
class NextDayScore:
    """How good a set of next-day forecasts was."""

    name: str
    forecasts: int
    auc: float  # 0.5 = no skill at ordering up days above down days
    brier: float
    base_brier: float  # Brier score of always stating the average chance
    calls: int
    call_share: float
    hit_rate: float
    rule: str
    rule_rate: float
    edge_t: Optional[float]  # lead over the rule in standard errors, counting days

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_next_day(forecasts: pd.DataFrame, column: str, name: str) -> NextDayScore:
    """Score one column of chances against what happened."""
    f = forecasts.dropna(subset=[column, "next_ret"])
    f = f[f["next_ret"] != 0.0]
    up = (f["next_ret"] > 0).astype(int)
    p = f[column].astype(float)
    called = (p >= BUY_FROM) | (p <= SELL_TO)
    right = ((p >= BUY_FROM).astype(int) == up)[called].astype(float)
    up_called = up[called].astype(float)
    buy_rule = float(up_called.mean()) if len(up_called) else float("nan")
    rule = "always BUY" if buy_rule >= 0.5 else "always SELL"
    rule_right = up_called if rule == "always BUY" else 1.0 - up_called
    rate = float(up.mean())
    return NextDayScore(
        name=name,
        forecasts=len(f),
        auc=float(roc_auc_score(up, p)),
        brier=float(((p - up) ** 2).mean()),
        base_brier=rate * (1 - rate),
        calls=int(called.sum()),
        call_share=float(called.mean()),
        hit_rate=float(right.mean()) if len(right) else float("nan"),
        rule=rule,
        rule_rate=float(rule_right.mean()) if len(right) else float("nan"),
        edge_t=_day_t(right - rule_right, f.loc[called, "trade_date"]),
    )


@dataclass
class TenDayScore:
    """Holding the model's best stocks for ten sessions, against holding all of them."""

    name: str
    days: int
    picks_per_day: float
    order_skill: float  # average daily rank correlation between forecast and result
    order_t: float
    average: float  # mean ten-session return of all member stocks
    picks: float  # the same for the picked stocks
    lead: float  # picks minus average, before costs
    lead_t: float
    turnover: float  # share of the picks replaced after ten sessions
    lead_after_costs: float
    beat_middle: float  # share of picks that beat the middle stock
    by_year: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_ten_day(
    forecasts: pd.DataFrame,
    name: str,
    top: int = TOP_STOCKS,
    strong_from: float = 0.0,
    costs: Optional[TransactionCostModel] = None,
    horizon: int = HORIZON,
) -> TenDayScore:
    """Buy the ``top`` stocks each day at the next open and hold them ten sessions.

    With ``strong_from`` only stocks at least that likely to beat the middle one are bought,
    and days without one are left out. Ten-day results overlap, so t-values count one
    observation per ten sessions.
    """
    f = forecasts.dropna(subset=["ten_day", "trade_ret"])
    by_day = f.groupby("trade_date")
    skill = by_day[["ten_day", "trade_ret"]].apply(
        lambda d: d["ten_day"].corr(d["trade_ret"], method="spearman")
    )
    skill = skill.dropna()
    ranks = by_day["ten_day"].rank(ascending=False, method="first")
    picked = f[(ranks <= top) & (f["ten_day"] >= strong_from)]
    average = by_day["trade_ret"].mean()
    mine = picked.groupby("trade_date")["trade_ret"].mean()
    lead = (mine - average).dropna()
    names = picked.groupby("trade_date")["symbol"].agg(set)
    names = names.reindex(average.index)
    replaced = [
        len(now - before) / len(now)
        for now, before in zip(names.iloc[horizon:], names.iloc[:-horizon], strict=True)
        if isinstance(now, set) and isinstance(before, set) and now
    ]
    turnover = float(np.mean(replaced)) if replaced else 1.0
    round_trip = 2 * (costs or TransactionCostModel()).total_one_way_pct

    def t_value(x: pd.Series) -> float:
        n = len(x) / horizon
        sd = float(x.std())
        return float(x.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan")

    years = lead.groupby(pd.DatetimeIndex(lead.index).year).mean()
    return TenDayScore(
        name=name,
        days=len(lead),
        picks_per_day=float(len(picked) / max(len(mine), 1)),
        order_skill=float(skill.mean()),
        order_t=t_value(skill),
        average=float(average.mean()),
        picks=float(mine.mean()),
        lead=float(lead.mean()),
        lead_t=t_value(lead),
        turnover=turnover,
        lead_after_costs=float(lead.mean() - round_trip * turnover),
        beat_middle=float((picked["excess"] > 0).mean()),
        by_year={int(str(y)): float(v) for y, v in years.items()},
    )


def default_period() -> tuple[datetime.date, datetime.date]:
    """The test period: from January 2025 (nothing was tuned on it) until today."""
    return datetime.date(2025, 1, 1), datetime.date.today()
