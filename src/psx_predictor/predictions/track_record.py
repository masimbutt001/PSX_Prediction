"""The fair track record: one call per stock per session, made before the market opened.

The registry keeps every forecast ever logged, including re-runs and forecasts logged after
the session they were about had already started. Counting all of them would count some days
twice and give credit for calls nobody could have used. Everything that scores the live
forecasts (audit, calibration, dashboard, API) goes through this module.
"""

import datetime
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from psx_predictor.news.calendar import PSXMarketCalendar

# Below these, a lead over the simple rule is reported as possible luck.
MIN_DAYS_FOR_VERDICT = 40
MIN_T_FOR_VERDICT = 2.0


def fair_calls(preds: pd.DataFrame, calendar: Optional[PSXMarketCalendar] = None) -> pd.DataFrame:
    """One row per (symbol, target_date) with an `on_time` column.

    The kept row is the last forecast logged before that session opened. When every forecast
    for the session came later, the newest one is kept with `on_time` False: it can be shown,
    but it must not be scored.
    """
    if preds.empty or not {"symbol", "target_date"}.issubset(preds.columns):
        return preds
    cal = calendar or PSXMarketCalendar()
    out = preds.copy()
    out["target_date"] = out["target_date"].astype(str).str[:10]
    if "generated_at" in out.columns:
        made = pd.to_datetime(out["generated_at"], utc=True, errors="coerce", format="ISO8601")
        opens = {
            day: pd.Timestamp(cal.open_time(datetime.date.fromisoformat(day)))
            for day in out["target_date"].unique()
        }
        opened = pd.to_datetime(out["target_date"].map(opens), utc=True)
        out["on_time"] = (made < opened).to_numpy()
        out["_made"] = made
    else:
        out["on_time"] = True
        out["_made"] = pd.Timestamp(0, tz="UTC")
    out = out.sort_values(["target_date", "on_time", "_made"], kind="stable")
    out = out.drop_duplicates(subset=["symbol", "target_date"], keep="last")
    return out.drop(columns="_made").reset_index(drop=True)


def scored_calls(preds: pd.DataFrame, calendar: Optional[PSXMarketCalendar] = None) -> pd.DataFrame:
    """Fair calls whose session has closed, with an `actual_up` 0/1 column."""
    calls = fair_calls(preds, calendar)
    if calls.empty or "realized_outcome" not in calls.columns:
        return pd.DataFrame()
    res = calls[calls["on_time"] & calls["realized_outcome"].notna()].copy()
    if res.empty:
        return res
    res["actual_up"] = (res["realized_outcome"].astype(float) > 0).astype(int)
    res["is_correct"] = res["is_correct"].astype(bool)
    return res.reset_index(drop=True)


@dataclass(frozen=True)
class Scoreboard:
    """Live forecasts next to the simplest rule: always make the same call."""

    scored: int  # fair calls with a known result, HOLD included
    directional: int  # BUY and SELL calls only
    hit_rate: Optional[float]  # share of BUY and SELL calls that were right
    rule: Optional[str]  # "always SELL" or "always BUY", whichever did better
    rule_rate: Optional[float]  # how often that rule was right on the same calls
    holds: int
    hold_rate: Optional[float]
    brier: Optional[float]
    base_brier: Optional[float]  # Brier score of always stating the average chance
    days: int
    edge_t: Optional[float]  # lead over the rule in standard errors, counting days
    verdict: str

    @property
    def edge(self) -> Optional[float]:
        """Hit rate minus the simple rule's, or None without scored calls."""
        if self.hit_rate is None or self.rule_rate is None:
            return None
        return self.hit_rate - self.rule_rate

    @property
    def rule_label(self) -> str:
        """The rule as the start of a sentence, e.g. "Always SELL"."""
        return f"A{self.rule[1:]}" if self.rule else ""

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "edge": self.edge, "rule_label": self.rule_label}


def _day_t(diff: pd.Series, days: pd.Series) -> Optional[float]:
    """t-value of the daily average difference. Calls on one day move together, so a day
    counts as one observation, not thirty."""
    daily = diff.groupby(days).mean()
    if len(daily) < 5:
        return None
    sd = float(daily.std(ddof=1))
    if sd == 0.0:
        return None
    return float(daily.mean() / (sd / np.sqrt(len(daily))))


def _verdict(edge: Optional[float], t: Optional[float], days: int) -> str:
    if edge is None:
        return "No scored BUY or SELL calls yet."
    if edge <= 0:
        return "Not better than the simple rule."
    if days < MIN_DAYS_FOR_VERDICT or t is None or t < MIN_T_FOR_VERDICT:
        return "Ahead of the simple rule, but this could still be luck."
    return "Ahead of the simple rule by more than luck would explain."


def scoreboard(scored: pd.DataFrame) -> Scoreboard:
    """Score `scored_calls` rows against the better of always-BUY and always-SELL."""
    if scored.empty:
        return Scoreboard(
            0, 0, None, None, None, 0, None, None, None, 0, None, _verdict(None, None, 0)
        )
    p = scored["up_probability"].astype(float).to_numpy()
    y = scored["actual_up"].to_numpy(dtype=float)
    signal = scored["signal"].astype(str).str.upper()
    holds = scored[signal == "HOLD"]
    calls = scored[signal.isin(["BUY", "SELL"])]

    hit = rule_rate = t = None
    rule = None
    if not calls.empty:
        up = calls["actual_up"].astype(float)
        right = calls["is_correct"].astype(float)
        hit = float(right.mean())
        rule = "always BUY" if up.mean() > 0.5 else "always SELL"
        rule_right = up if rule == "always BUY" else 1.0 - up
        rule_rate = float(rule_right.mean())
        t = _day_t(right - rule_right, calls["target_date"].astype(str))
    days = int(scored["target_date"].nunique())
    edge = None if hit is None or rule_rate is None else hit - rule_rate
    base = float(y.mean())
    return Scoreboard(
        scored=len(scored),
        directional=len(calls),
        hit_rate=hit,
        rule=rule,
        rule_rate=rule_rate,
        holds=len(holds),
        hold_rate=float(holds["is_correct"].mean()) if len(holds) else None,
        brier=float(np.mean((p - y) ** 2)),
        base_brier=float(np.mean((base - y) ** 2)),
        days=days,
        edge_t=t,
        verdict=_verdict(edge, t, days),
    )
