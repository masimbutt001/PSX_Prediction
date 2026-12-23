"""Library of rule-based long/flat strategies and an all-strategies comparison.

Phase 2 of the quant-trading plan: the ideas from je-suis-tm/quant-trading (MACD /
moving-average crossover, Awesome Oscillator saucer, Heikin-Ashi, Parabolic SAR,
Bollinger W-bottom, RSI head-and-shoulders, Dual Thrust) reimplemented for PSX:

- long or flat only (KMI-30 is a Shariah universe and retail short selling is not
  practical on PSX), so "go short" becomes "sell and wait in cash";
- daily bars only (Dual Thrust is adapted from intraday to daily closes);
- every strategy runs on the same split/bonus/dividend-adjusted prices through the
  existing `BacktestSimulator`, so PSX costs and circuit locks apply alike;
- signals are decided on a session's close and filled at that close.

Each strategy turns the prepared frame (OHLCV plus every technical feature) into a
target position per session: 1.0 = hold the stock, 0.0 = hold cash.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd

from psx_predictor.backtesting.metrics import calculate_backtest_metrics
from psx_predictor.backtesting.periods import split_summary
from psx_predictor.backtesting.simulator import (
    BacktestSimulator,
    OrderSide,
    SimulationResult,
    TransactionCostModel,
)
from psx_predictor.backtesting.universe import Membership

# Every strategy in a comparison starts once SMA 200 exists, so all of them (and the
# swing strategy) cover the same sessions.
WARMUP_SESSIONS = 200


def hold_from_events(
    entries: np.ndarray,
    exits: np.ndarray,
    close: Optional[np.ndarray] = None,
    stops: Optional[np.ndarray] = None,
    max_hold: int = 0,
) -> np.ndarray:
    """Positions from entry/exit events.

    Enter on an entry while flat; leave on an exit, when the close falls below the stop
    set at entry (`stops[i]` at the entry session), or after `max_hold` sessions (0 = no
    time limit). Exit wins over entry on the same session.
    """
    n = len(entries)
    pos = np.zeros(n)
    holding, held, stop = False, 0, -np.inf
    for i in range(n):
        if holding:
            held += 1
            hit_stop = close is not None and close[i] < stop
            if bool(exits[i]) or hit_stop or (max_hold and held >= max_hold):
                holding = False
        elif bool(entries[i]) and not bool(exits[i]):
            holding, held = True, 0
            stop = float(stops[i]) if stops is not None and np.isfinite(stops[i]) else -np.inf
        pos[i] = 1.0 if holding else 0.0
    return pos


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    return df[name].to_numpy(dtype=float) if name in df.columns else np.full(len(df), np.nan)


# --------------------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------------------


def ma_crossover(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> np.ndarray:
    """Hold while the fast simple moving average is above the slow one (the repo's
    "MACD oscillator")."""
    c = df["close"].astype(float)
    f = c.rolling(fast, min_periods=fast).mean()
    s = c.rolling(slow, min_periods=slow).mean()
    return np.where(f > s, 1.0, 0.0)


def macd_signal(df: pd.DataFrame) -> np.ndarray:
    """Hold while the MACD line (12/26) is above its 9-session signal line."""
    return np.where(_col(df, "macd_line") > _col(df, "macd_signal"), 1.0, 0.0)


def ao_saucer(df: pd.DataFrame) -> np.ndarray:
    """Buy a bullish Awesome Oscillator saucer; sell on a bearish saucer or when AO
    drops below zero."""
    sauc = _col(df, "ao_saucer")
    ao = _col(df, "ao")
    return hold_from_events(sauc == 1.0, (sauc == -1.0) | (ao < 0))


def heikin_ashi(df: pd.DataFrame) -> np.ndarray:
    """Buy after two rising Heikin-Ashi candles in a row; sell after two falling ones."""
    streak = _col(df, "ha_streak")
    return hold_from_events(streak >= 2, streak <= -2)


def parabolic_sar(df: pd.DataFrame) -> np.ndarray:
    """Hold while the Parabolic SAR is below the price (uptrend)."""
    return np.where(_col(df, "psar_dir") > 0, 1.0, 0.0)


def bollinger_w_bottom(df: pd.DataFrame, max_hold: int = 20) -> np.ndarray:
    """Buy a W-bottom breakout; sell at the upper band, below the lower band, or after
    `max_hold` sessions."""
    c = df["close"].to_numpy(dtype=float)
    exits = (c >= _col(df, "bb_upper")) | (c < _col(df, "bb_lower"))
    return hold_from_events(_col(df, "bb_w_bottom") == 1.0, exits, max_hold=max_hold)


def rsi_pattern(df: pd.DataFrame, max_hold: int = 20) -> np.ndarray:
    """Buy an inverse head-and-shoulders on RSI; sell on a head-and-shoulders top, when
    RSI goes above 70, or after `max_hold` sessions."""
    hs = _col(df, "rsi_hs")
    return hold_from_events(hs == 1.0, (hs == -1.0) | (_col(df, "rsi_14") > 70), max_hold=max_hold)


def candle_reversal(df: pd.DataFrame, max_hold: int = 10) -> np.ndarray:
    """Buy a hammer or inverted hammer after a fall; sell if the close breaks the signal
    candle's low, on a shooting star / hanging man, or after `max_hold` sessions."""
    entries = (_col(df, "cdl_hammer") == 1.0) | (_col(df, "cdl_inverted_hammer") == 1.0)
    exits = (_col(df, "cdl_shooting_star") == 1.0) | (_col(df, "cdl_hanging_man") == 1.0)
    low = df["low"].to_numpy(dtype=float) if "low" in df else df["close"].to_numpy(dtype=float)
    return hold_from_events(
        entries, exits, close=df["close"].to_numpy(dtype=float), stops=low, max_hold=max_hold
    )


def dual_thrust(
    df: pd.DataFrame, lookback: int = 4, k1: float = 0.5, k2: float = 0.5
) -> np.ndarray:
    """Dual Thrust on daily closes.

    Range = max(highest high - lowest close, highest close - lowest low) over the
    previous `lookback` sessions. Buy when the close is above open + k1 x range; sell
    when it is below open - k2 x range. (The original trades intraday breaks of these
    levels; with daily bars only the close can be acted on.)
    """
    h = df["high"].astype(float)
    lo = df["low"].astype(float)
    c = df["close"].astype(float)
    o = df["open"].astype(float).fillna(c)
    hh = h.shift(1).rolling(lookback, min_periods=lookback).max()
    ll = lo.shift(1).rolling(lookback, min_periods=lookback).min()
    hc = c.shift(1).rolling(lookback, min_periods=lookback).max()
    lc = c.shift(1).rolling(lookback, min_periods=lookback).min()
    rng = pd.concat([hh - lc, hc - ll], axis=1).max(axis=1)
    entries = (c > o + k1 * rng).to_numpy()
    exits = (c < o - k2 * rng).to_numpy()
    return hold_from_events(entries, exits)


def one_day_momentum(df: pd.DataFrame) -> np.ndarray:
    """Hold the day after an up close (naive persistence)."""
    return np.where(df["close"].astype(float).pct_change().fillna(0.0) > 0.0, 1.0, 0.0)


@dataclass(frozen=True)
class Strategy:
    """One entry in the library."""

    key: str
    name: str
    description: str
    signals: Callable[[pd.DataFrame], np.ndarray]
    source: str = "quant-trading"


STRATEGIES: dict[str, Strategy] = {
    s.key: s
    for s in (
        Strategy(
            "ma_crossover",
            "MA crossover 20/50",
            "Hold while SMA 20 is above SMA 50.",
            ma_crossover,
        ),
        Strategy(
            "macd",
            "MACD signal cross",
            "Hold while the MACD line is above its signal line.",
            macd_signal,
        ),
        Strategy(
            "ao_saucer",
            "Awesome Oscillator saucer",
            "Buy a bullish saucer; sell on a bearish saucer or AO below zero.",
            ao_saucer,
        ),
        Strategy(
            "heikin_ashi",
            "Heikin-Ashi trend",
            "Buy after two rising Heikin-Ashi candles; sell after two falling ones.",
            heikin_ashi,
        ),
        Strategy(
            "psar",
            "Parabolic SAR",
            "Hold while the SAR dots are under the price.",
            parabolic_sar,
        ),
        Strategy(
            "bb_w_bottom",
            "Bollinger W-bottom",
            "Buy a W-bottom breakout; sell at the upper band, below the lower band or "
            "after 20 sessions.",
            bollinger_w_bottom,
        ),
        Strategy(
            "rsi_pattern",
            "RSI head-and-shoulders",
            "Buy an inverse head-and-shoulders on RSI; sell on a top, RSI above 70 or "
            "after 20 sessions.",
            rsi_pattern,
        ),
        Strategy(
            "candle_reversal",
            "Hammer reversal",
            "Buy a hammer or inverted hammer after a fall; stop below its low, sell on a "
            "shooting star or hanging man, or after 10 sessions.",
            candle_reversal,
        ),
        Strategy(
            "dual_thrust",
            "Dual Thrust (daily)",
            "Buy when the close breaks above open + half the recent range; sell below "
            "open - half the range.",
            dual_thrust,
        ),
        Strategy(
            "momentum_1d",
            "1-day momentum",
            "Hold the day after an up close.",
            one_day_momentum,
            source="baseline",
        ),
    )
}


def get_strategy(key_or_name: str) -> Strategy:
    """Look a strategy up by key ('psar') or display name ('Parabolic SAR')."""
    k = key_or_name.strip()
    if k.lower() in STRATEGIES:
        return STRATEGIES[k.lower()]
    for s in STRATEGIES.values():
        if s.name.lower() == k.lower():
            return s
    raise KeyError(f"Unknown strategy '{key_or_name}'. Choose one of: {', '.join(STRATEGIES)}")


# --------------------------------------------------------------------------------------
# Running and comparing
# --------------------------------------------------------------------------------------


def prepare_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Adjusted OHLCV plus every technical feature (shared with the swing strategy)."""
    from psx_predictor.backtesting.swing import prepare_swing_frame

    return prepare_swing_frame(prices)


@dataclass
class StrategyRun:
    """One strategy on one stock, next to buy-and-hold over the same sessions."""

    strategy: Strategy
    symbol: str
    simulation: SimulationResult
    benchmark: SimulationResult
    risk_free_rate: float = 0.12
    notes: list[str] = field(default_factory=list)

    @property
    def exposure(self) -> float:
        eq = self.simulation.equity_curve
        if eq.empty or "shares" not in eq:
            return 0.0
        return float((eq["shares"] > 0).mean())

    def periods(self, split_date: Optional[dt.date] = None) -> dict[str, Any]:
        entries = [t.trade_date for t in self.simulation.trades if t.side == OrderSide.BUY]
        return split_summary(
            self.simulation.equity_curve,
            self.benchmark.equity_curve,
            self.simulation.initial_cash,
            split_date=split_date,
            trade_entry_dates=entries,
        )

    def summary(self, split_date: Optional[dt.date] = None) -> dict[str, Any]:
        m = calculate_backtest_metrics(self.simulation, risk_free_rate=self.risk_free_rate)
        b = calculate_backtest_metrics(self.benchmark, risk_free_rate=self.risk_free_rate)
        p = self.periods(split_date)
        return {
            "symbol": self.symbol,
            "strategy": self.strategy.name,
            "key": self.strategy.key,
            "trades": m.total_trades,
            "win_rate": m.win_rate,
            "total_return": m.total_return,
            "max_drawdown": m.max_drawdown,
            "sharpe": m.sharpe_ratio,
            "exposure": self.exposure,
            "bh_return": b.total_return,
            "bh_max_drawdown": b.max_drawdown,
            "split_date": p.get("split_date"),
            "early_return": p.get("early_return", np.nan),
            "early_bh_return": p.get("early_bh_return", np.nan),
            "later_return": p.get("later_return", np.nan),
            "later_bh_return": p.get("later_bh_return", np.nan),
            "later_trades": p.get("later_trades", 0),
        }


def run_strategy(
    prices: pd.DataFrame,
    strategy: Strategy | str,
    symbol: str = "ASSET",
    initial_cash: float = 1_000_000.0,
    risk_free_rate: float = 0.12,
    frame: Optional[pd.DataFrame] = None,
    warmup: int = WARMUP_SESSIONS,
    in_index: Optional[Membership] = None,
) -> StrategyRun:
    """Backtest one library strategy on one stock's daily prices.

    `frame` (from `prepare_frame`) can be passed to reuse indicators across strategies.
    Sessions before `warmup` only feed the indicators. With `in_index` both the strategy
    and buy-and-hold own the stock only on days it was in the index.
    """
    strat = get_strategy(strategy) if isinstance(strategy, str) else strategy
    full = frame if frame is not None else prepare_frame(prices)
    if len(full) <= warmup + 20:
        raise ValueError(
            f"Not enough price history for {symbol}: need more than {warmup + 20} sessions "
            f"(have {len(full)})."
        )
    sig = np.nan_to_num(np.asarray(strat.signals(full), dtype=float), nan=0.0)
    df = full.iloc[warmup:].reset_index(drop=True)
    sig = sig[warmup:]
    member = np.ones(len(df)) if in_index is None else in_index(df["trade_date"]).astype(float)
    sig = sig * member
    costs = TransactionCostModel()
    sim = BacktestSimulator(initial_cash=initial_cash, cost_model=costs).simulate(
        df=df, signals=sig, symbol=symbol, strategy_name=strat.name
    )
    bench = BacktestSimulator(initial_cash=initial_cash, cost_model=costs).simulate(
        df=df, signals=member, symbol=symbol, strategy_name="Buy and hold"
    )
    notes = list(full.attrs.get("action_notes", []))
    return StrategyRun(strat, symbol, sim, bench, risk_free_rate, notes)


def compare_strategies(
    prices_by_symbol: dict[str, pd.DataFrame],
    strategies: Optional[Iterable[str]] = None,
    initial_cash: float = 1_000_000.0,
    risk_free_rate: float = 0.12,
    split_date: Optional[dt.date] = None,
    include_swing: bool = True,
    swing_inputs: Optional[Callable[[str], dict[str, Any]]] = None,
    membership: Optional[dict[str, Membership]] = None,
) -> pd.DataFrame:
    """One row per (stock, strategy) with full-period, early and later results and
    buy-and-hold over the same sessions. `swing_inputs(symbol)` may return keyword
    arguments for the swing backtest (blackout windows, market filter). `membership`
    limits each stock to the days it was in the index (see `backtesting.universe`)."""
    keys = list(strategies) if strategies is not None else list(STRATEGIES)
    rows: list[dict[str, Any]] = []
    for sym, prices in prices_by_symbol.items():
        if prices is None or prices.empty or len(prices) <= WARMUP_SESSIONS + 20:
            continue
        frame = prepare_frame(prices)
        in_index = (membership or {}).get(sym)
        for k in keys:
            try:
                run = run_strategy(
                    prices, k, sym, initial_cash, risk_free_rate, frame=frame, in_index=in_index
                )
                rows.append(run.summary(split_date))
            except ValueError:
                continue
        if include_swing:
            rows.extend(
                _swing_rows(
                    prices, sym, initial_cash, risk_free_rate, split_date, swing_inputs, in_index
                )
            )
    return pd.DataFrame(rows)


def _swing_rows(
    prices: pd.DataFrame,
    sym: str,
    initial_cash: float,
    risk_free_rate: float,
    split_date: Optional[dt.date],
    swing_inputs: Optional[Callable[[str], dict[str, Any]]],
    in_index: Optional[Membership] = None,
) -> list[dict[str, Any]]:
    from psx_predictor.backtesting.swing import STRATEGY_NAME, run_swing_backtest

    try:
        kwargs = swing_inputs(sym) if swing_inputs else {}
        res = run_swing_backtest(
            prices,
            sym,
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate,
            in_index=in_index,
            **kwargs,
        )
    except ValueError:
        return []
    s, p = res.summary(), res.periods(split_date)
    return [
        {
            "symbol": sym,
            "strategy": STRATEGY_NAME,
            "key": "swing",
            "trades": s["trades"],
            "win_rate": s["win_rate"],
            "total_return": s["total_return"],
            "max_drawdown": s["max_drawdown"],
            "sharpe": res.metrics.sharpe_ratio,
            "exposure": s["exposure"],
            "bh_return": s["bh_return"],
            "bh_max_drawdown": s["bh_max_drawdown"],
            "split_date": p.get("split_date"),
            "early_return": p.get("early_return", np.nan),
            "early_bh_return": p.get("early_bh_return", np.nan),
            "later_return": p.get("later_return", np.nan),
            "later_bh_return": p.get("later_bh_return", np.nan),
            "later_trades": p.get("later_trades", 0),
        }
    ]


def summarize_comparison(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per strategy, averaged over stocks, best later-period result first.

    `later_beats_bh` counts the stocks where the strategy beat buy-and-hold in the later
    period; `later_excess` is the average later-period return minus buy-and-hold's.
    """
    if rows.empty:
        return pd.DataFrame()
    r = rows.copy()
    r["later_excess"] = r["later_return"] - r["later_bh_return"]
    r["beats"] = (r["later_return"] > r["later_bh_return"]).astype(int)
    r["has_later"] = r["later_return"].notna().astype(int)
    out = (
        r.groupby("strategy")
        .agg(
            stocks=("symbol", "nunique"),
            trades=("trades", "mean"),
            win_rate=("win_rate", "mean"),
            total_return=("total_return", "mean"),
            max_drawdown=("max_drawdown", "mean"),
            exposure=("exposure", "mean"),
            bh_return=("bh_return", "mean"),
            early_return=("early_return", "mean"),
            later_return=("later_return", "mean"),
            later_bh_return=("later_bh_return", "mean"),
            later_excess=("later_excess", "mean"),
            later_beats_bh=("beats", "sum"),
            later_stocks=("has_later", "sum"),
        )
        .sort_values("later_excess", ascending=False)
        .reset_index()
    )
    return out
