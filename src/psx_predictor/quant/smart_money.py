"""Smart money footprints: accumulation and distribution read from daily price and volume.

Big buyers and sellers cannot hide their size. When they build or unload a position they
leave footprints in the daily bars: heavy volume, closes pinned near the high or low of
the day, and money flow that runs ahead of the price. This module turns those footprints
into one score per stock per session, from -100 (distribution) to +100 (accumulation),
with the reasons spelled out.

It cannot say *who* traded. On PSX, broker-driven pumps and retail rushes also make
volume spikes, so read the score as a clue to check, not a fact. `score_backtest`
measures whether the score has said anything about later returns.

All bars are adjusted for splits, bonus issues and dividends before anything is computed,
so a corporate action is not read as a crash or a volume burst.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

WINDOW = 20  # sessions for money flow and the volume baseline
SPIKE_RATIO = 2.0  # volume this many times its 20-session average is a spike
QUIET_MOVE = 0.01  # a spike that moves the price less than this is absorption
BIG_MOVE = 0.02  # a spike with a move this large at a 20-day extreme is strength/weakness
RECENT = 10  # sessions of spikes and divergences that count toward today's score
DIVERGENCE_MOVE = 0.03  # price must move this much over 20 sessions for a divergence
DIVERGENCE_FLOW = 0.10  # ...while net volume flow points the other way by this much
MIN_SESSIONS = WINDOW * 2

# Component weights in the final score (sum to 1).
WEIGHTS = {"money_flow": 0.35, "volume_flow": 0.25, "heavy_days": 0.25, "divergence": 0.15}

LABELS = (
    (40.0, "Strong accumulation"),
    (15.0, "Accumulation"),
    (-15.0, "Neutral"),
    (-40.0, "Distribution"),
)
LABEL_ORDER = [
    "Strong accumulation",
    "Accumulation",
    "Neutral",
    "Distribution",
    "Strong distribution",
]
HORIZONS = (5, 10, 20)


def label_for(score: float) -> str:
    """Plain-language bucket for a score."""
    if score is None or pd.isna(score):
        return "Not enough data"
    for floor, name in LABELS:
        if score >= floor:
            return name
    return "Strong distribution"


def _adjusted_bars(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily bars on the adjusted basis, indexed by session date, oldest first."""
    from psx_predictor.processing.corporate_actions import (
        adjusted_ohlcv,
        apply_corporate_actions,
    )

    need = {"trade_date", "high", "low", "close", "volume"}
    if prices is None or prices.empty or not need.issubset(prices.columns):
        return pd.DataFrame()
    df = prices.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df = df.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    df = df.reset_index(drop=True)
    if "symbol" not in df.columns:
        df["symbol"] = "ASSET"
    df, _ = apply_corporate_actions(df)
    bars = adjusted_ohlcv(df)
    out = pd.DataFrame(
        {
            "high": bars["high"].astype(float),
            "low": bars["low"].astype(float),
            "close": bars["close"].astype(float),
            "volume": bars["volume"].astype(float).clip(lower=0.0).fillna(0.0),
        }
    )
    out.index = pd.Index(df["trade_date"], name="trade_date")
    return out[(out["close"] > 0)].dropna(subset=["high", "low", "close"])


def smart_money_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Footprints and the combined score for every session.

    Columns:
    - ``close``, ``volume``, ``ret``: adjusted close, volume and daily return.
    - ``clv``: where the close sits in the day's range, -1 (at the low) to +1 (at the high).
    - ``rel_volume``: volume over the average of the previous 20 sessions.
    - ``ad_line``: Accumulation/Distribution line (running sum of clv x volume).
    - ``obv``: On-Balance Volume (running sum of volume, signed by the day's direction).
    - ``cmf``: Chaikin Money Flow over 20 sessions, -1 to +1.
    - ``volume_flow``: OBV change over 20 sessions divided by their total volume, -1 to +1.
    - ``spike_up`` / ``spike_down``: heavy-volume day that rose (fell) 1% or more and closed
      in the top (bottom) half of its range.
    - ``absorption``: heavy volume but the price barely moved (big orders soaking up the
      other side); ``absorption_side`` is +1 when it closed in the top half of the range.
    - ``strength`` / ``weakness``: heavy-volume breakout to a 20-day high, or breakdown to a
      20-day low, with a move of 2% or more.
    - ``bull_divergence`` / ``bear_divergence``: over 20 sessions the price fell (rose) 3%+
      while net volume flowed in (out).
    - ``score`` (-100..100) and ``label``.
    """
    bars = _adjusted_bars(prices)
    if len(bars) < MIN_SESSIONS:
        return pd.DataFrame()
    high, low, close, vol = bars["high"], bars["low"], bars["close"], bars["volume"]
    rng = (high - low).replace(0.0, np.nan)
    clv = (((close - low) - (high - close)) / rng).fillna(0.0).clip(-1.0, 1.0)
    ret = close.pct_change()
    direction = np.sign(close.diff().fillna(0.0))

    base = vol.shift(1).rolling(WINDOW, min_periods=WINDOW).mean()
    rel = vol / base.replace(0.0, np.nan)
    vol_sum = vol.rolling(WINDOW, min_periods=WINDOW).sum().replace(0.0, np.nan)
    ad_line = (clv * vol).cumsum()
    obv = (direction * vol).cumsum()
    cmf = (clv * vol).rolling(WINDOW, min_periods=WINDOW).sum() / vol_sum
    volume_flow = obv.diff(WINDOW) / vol_sum

    spike = rel >= SPIKE_RATIO
    spike_up = spike & (ret >= QUIET_MOVE) & (clv > 0)
    spike_down = spike & (ret <= -QUIET_MOVE) & (clv < 0)
    absorption = spike & (ret.abs() < QUIET_MOVE)
    absorption_side = np.where(absorption, np.where(clv >= 0, 1.0, -1.0), 0.0)
    hi20 = high.rolling(WINDOW, min_periods=WINDOW).max()
    lo20 = low.rolling(WINDOW, min_periods=WINDOW).min()
    strength = spike & (ret >= BIG_MOVE) & (close >= hi20.shift(1))
    weakness = spike & (ret <= -BIG_MOVE) & (close <= lo20.shift(1))

    move20 = close.pct_change(WINDOW)
    bull_div = (move20 <= -DIVERGENCE_MOVE) & (volume_flow >= DIVERGENCE_FLOW)
    bear_div = (move20 >= DIVERGENCE_MOVE) & (volume_flow <= -DIVERGENCE_FLOW)

    # --- components, each -1..1 ---
    c_money = (cmf / 0.25).clip(-1.0, 1.0)
    c_flow = (volume_flow / 0.30).clip(-1.0, 1.0)
    heavy = (
        spike_up.astype(float)
        - spike_down.astype(float)
        + 0.5 * pd.Series(absorption_side, index=bars.index)
        + 0.5 * strength.astype(float)
        - 0.5 * weakness.astype(float)
    )
    c_heavy = (heavy.rolling(RECENT, min_periods=1).sum() / 2.0).clip(-1.0, 1.0)
    c_div = (
        bull_div.astype(float).rolling(RECENT, min_periods=1).max()
        - bear_div.astype(float).rolling(RECENT, min_periods=1).max()
    )
    score = 100.0 * (
        WEIGHTS["money_flow"] * c_money
        + WEIGHTS["volume_flow"] * c_flow
        + WEIGHTS["heavy_days"] * c_heavy
        + WEIGHTS["divergence"] * c_div
    )
    score = score.where(cmf.notna() & volume_flow.notna())

    out = pd.DataFrame(
        {
            "close": close,
            "volume": vol,
            "ret": ret,
            "clv": clv,
            "rel_volume": rel,
            "ad_line": ad_line,
            "obv": obv,
            "cmf": cmf,
            "volume_flow": volume_flow,
            "spike_up": spike_up,
            "spike_down": spike_down,
            "absorption": absorption,
            "absorption_side": absorption_side,
            "strength": strength,
            "weakness": weakness,
            "bull_divergence": bull_div,
            "bear_divergence": bear_div,
            "c_money_flow": c_money,
            "c_volume_flow": c_flow,
            "c_heavy_days": c_heavy,
            "c_divergence": c_div,
            "score": score.round(1),
        },
        index=bars.index,
    )
    out["label"] = out["score"].map(label_for)
    return out


def _count(frame: pd.DataFrame, col: str, n: int = RECENT) -> int:
    return int(frame[col].tail(n).sum())


def reasons(frame: pd.DataFrame) -> list[str]:
    """Plain sentences behind the latest score, strongest first."""
    if frame is None or frame.empty:
        return []
    last = frame.iloc[-1]
    out: list[tuple[float, str]] = []
    cmf = float(last["cmf"])
    if abs(cmf) >= 0.05:
        side = "near the high" if cmf > 0 else "near the low"
        out.append(
            (
                abs(last["c_money_flow"]),
                f"Over 20 sessions the stock tended to close {side} of the day on its "
                f"heavier days (money flow {cmf:+.2f}).",
            )
        )
    vf = float(last["volume_flow"])
    if abs(vf) >= 0.05:
        side = "up days" if vf > 0 else "down days"
        out.append(
            (
                abs(last["c_volume_flow"]),
                f"Volume on {side} beat the other side by {abs(vf):.0%} of all volume traded "
                "over 20 sessions.",
            )
        )
    for col, text in (
        ("spike_up", "heavy-volume up day{s} that closed strong"),
        ("spike_down", "heavy-volume down day{s} that closed weak"),
        ("strength", "volume breakout{s} to a 20-day high"),
        ("weakness", "volume breakdown{s} to a 20-day low"),
    ):
        k = _count(frame, col)
        if k:
            out.append(
                (
                    0.5 + 0.1 * k,
                    f"{k} {text.format(s='' if k == 1 else 's')} in the last {RECENT} sessions.",
                )
            )
    recent = frame.tail(RECENT)
    absorbed = recent[recent["absorption"]]
    if not absorbed.empty:
        up = int((absorbed["absorption_side"] > 0).sum())
        down = len(absorbed) - up
        parts = []
        if up:
            parts.append(f"{up} closed in the top half (selling soaked up)")
        if down:
            parts.append(f"{down} in the bottom half (buying soaked up)")
        out.append(
            (
                0.45,
                f"{len(absorbed)} heavy-volume day{'s' if len(absorbed) > 1 else ''} with "
                f"almost no price change: {', '.join(parts)}.",
            )
        )
    if bool(recent["bull_divergence"].any()):
        out.append(
            (0.6, "Price fell over 20 sessions while volume kept flowing in (bullish divergence).")
        )
    if bool(recent["bear_divergence"].any()):
        out.append(
            (0.6, "Price rose over 20 sessions while volume flowed out (bearish divergence).")
        )
    rel = last["rel_volume"]
    if pd.notna(rel):
        out.append((0.0, f"Latest session traded {float(rel):.1f}x its 20-session average volume."))
    return [t for _, t in sorted(out, key=lambda x: -x[0])]


@dataclass(frozen=True)
class SmartMoneyReading:
    """The latest score for one stock."""

    symbol: str
    date: Any
    close: float
    score: float
    label: str
    score_5d_ago: Optional[float]
    cmf: float
    volume_flow: float
    rel_volume: float
    spikes_up: int
    spikes_down: int
    absorption: int
    divergence: str
    reasons: list[str]

    def to_row(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "date": self.date,
            "close": self.close,
            "score": self.score,
            "label": self.label,
            "score_change_5d": (
                None if self.score_5d_ago is None else round(self.score - self.score_5d_ago, 1)
            ),
            "cmf_20": round(self.cmf, 3),
            "volume_flow_20": round(self.volume_flow, 3),
            "rel_volume": round(self.rel_volume, 2) if pd.notna(self.rel_volume) else None,
            "spikes_up_10d": self.spikes_up,
            "spikes_down_10d": self.spikes_down,
            "absorption_10d": self.absorption,
            "divergence": self.divergence,
            "top_reason": self.reasons[0] if self.reasons else "",
        }


def latest_reading(symbol: str, frame: pd.DataFrame) -> Optional[SmartMoneyReading]:
    """Summarise the last session of `smart_money_frame` (None if no score yet)."""
    if frame is None or frame.empty:
        return None
    scored = frame.dropna(subset=["score"])
    if scored.empty:
        return None
    last = scored.iloc[-1]
    prev = scored["score"].iloc[-6] if len(scored) > 5 else None
    recent = scored.tail(RECENT)
    div = (
        "Bullish"
        if bool(recent["bull_divergence"].any())
        else "Bearish"
        if bool(recent["bear_divergence"].any())
        else ""
    )
    return SmartMoneyReading(
        symbol=symbol,
        date=scored.index[-1],
        close=float(last["close"]),
        score=float(last["score"]),
        label=str(last["label"]),
        score_5d_ago=None if prev is None or pd.isna(prev) else float(prev),
        cmf=float(last["cmf"]),
        volume_flow=float(last["volume_flow"]),
        rel_volume=float(last["rel_volume"]) if pd.notna(last["rel_volume"]) else float("nan"),
        spikes_up=_count(scored, "spike_up"),
        spikes_down=_count(scored, "spike_down"),
        absorption=_count(scored, "absorption"),
        divergence=div,
        reasons=reasons(scored),
    )


def load_prices(paths: dict[str, Any], symbols: Iterable[str]) -> dict[str, pd.DataFrame]:
    """Processed daily prices per symbol (stocks without a file are left out)."""
    from psx_predictor.quant.data import read_or_empty

    out = {}
    for sym in symbols:
        df = read_or_empty(paths["processed_prices"] / f"{sym}.parquet")
        if not df.empty:
            out[sym] = df
    return out


def scan(prices_by_symbol: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Latest reading for every stock, highest score first."""
    rows = []
    for sym, prices in prices_by_symbol.items():
        reading = latest_reading(sym, smart_money_frame(prices))
        if reading is not None:
            rows.append(reading.to_row())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- backtest


def forward_returns(frame: pd.DataFrame, horizons: Iterable[int] = HORIZONS) -> pd.DataFrame:
    """Score, label and the return from each close to the close `h` sessions later."""
    out = frame[["score", "label"]].copy()
    for h in horizons:
        out[f"fwd_{h}"] = frame["close"].shift(-h) / frame["close"] - 1.0
    return out.dropna(subset=["score"])


def _auc(score: pd.Series, up: pd.Series) -> Optional[float]:
    """Chance a random rising case had a higher score than a random falling one."""
    pos, neg = score[up], score[~up]
    if len(pos) < 5 or len(neg) < 5:
        return None
    ranks = pd.concat([pos, neg]).rank()
    r_pos = ranks.iloc[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score_backtest(
    frames: dict[str, pd.DataFrame],
    horizons: Iterable[int] = HORIZONS,
    split_date: Optional[Any] = None,
    membership: Optional[dict[str, Any]] = None,
) -> dict[str, pd.DataFrame]:
    """Does a high score lead to better returns than usual?

    For each label bucket and horizon: how many stock-sessions, their average forward
    return, the excess over the average of *all* sessions of the same stocks (the
    buy-and-hold baseline), and how often the return was positive. Each stock's
    returns are compared with its own average, so a stock that rose a lot does not make
    its buckets look good.

    Results are given for the early period, the later period (from `split_date`, by
    default the last 30% of sessions) and all sessions. ``auc`` is the chance that, of
    two sessions, the one followed by a rise had the higher score (0.5 = no signal).

    With ``membership`` (see `backtesting.universe`) a stock counts only on the days it
    was in the index.

    Forward windows overlap, so neighbouring sessions are not independent; treat
    differences of a fraction of a percent as noise.
    """
    from psx_predictor.backtesting.periods import default_split_date

    horizons = tuple(horizons)
    parts = []
    for sym, frame in frames.items():
        if frame is None or frame.empty:
            continue
        fr = forward_returns(frame, horizons)
        if membership and sym in membership:
            fr = fr[membership[sym](fr.index)]
        if fr.empty:
            continue
        for h in horizons:
            col = f"fwd_{h}"
            fr[f"base_{h}"] = fr[col].mean()
        fr["symbol"] = sym
        parts.append(fr)
    if not parts:
        return {"buckets": pd.DataFrame(), "auc": pd.DataFrame()}
    pooled = pd.concat(parts)
    pooled["date"] = pd.to_datetime(pd.Series(pooled.index, index=pooled.index)).dt.date
    split = split_date or default_split_date(pooled["date"])
    periods = {"All": pooled}
    if split is not None:
        periods = {
            "Early": pooled[pooled["date"] < split],
            "Later": pooled[pooled["date"] >= split],
            "All": pooled,
        }

    bucket_rows, auc_rows = [], []
    for period, df in periods.items():
        for h in horizons:
            col, base = f"fwd_{h}", f"base_{h}"
            d = df.dropna(subset=[col])
            if d.empty:
                continue
            for label in LABEL_ORDER:
                g = d[d["label"] == label]
                if g.empty:
                    continue
                bucket_rows.append(
                    {
                        "period": period,
                        "horizon": h,
                        "label": label,
                        "sessions": len(g),
                        "stocks": g["symbol"].nunique(),
                        "avg_return": g[col].mean(),
                        "excess_vs_usual": (g[col] - g[base]).mean(),
                        "hit_rate": (g[col] > 0).mean(),
                    }
                )
            auc_rows.append(
                {
                    "period": period,
                    "horizon": h,
                    "sessions": len(d),
                    "auc": _auc(d["score"], d[col] > 0),
                    "usual_hit_rate": (d[col] > 0).mean(),
                    "split_date": split,
                }
            )
    return {"buckets": pd.DataFrame(bucket_rows), "auc": pd.DataFrame(auc_rows)}
