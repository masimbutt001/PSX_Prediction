"""The money side of the paper accounts: fills, costs, dividends and results.

Each account starts with the same pretend money. A stock it wants gets an equal part of the
account (one part per followed stock, or per pick for the ten-day account); the rest stays in
cash. Orders fill at the next
session's opening price with the usual PSX costs. No order fills in a stock that is locked at
its daily limit or did not trade that day; it is tried again the next day.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from psx_predictor.backtesting.simulator import TransactionCostModel
from psx_predictor.paper.decisions import (
    ACCOUNTS,
    HOLD_ALL,
    load_decisions,
    load_inputs,
    market_sessions,
    paper_dir,
    split_list,
    update_decisions,
)
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

START_CASH = 1_000_000.0
# With fewer sessions than this a lead says very little.
MIN_SESSIONS_FOR_VERDICT = 60
MIN_T_FOR_VERDICT = 2.0


@dataclass(frozen=True)
class Bar:
    """One stock's day as traded (not adjusted)."""

    open: float
    close: float
    split: float = 1.0  # shares after / shares before, on the day itself
    dividend: float = 0.0  # PKR per share owned before the day
    no_buy: bool = False  # locked at the upper limit from the open, or not traded
    no_sell: bool = False


def day_bars(prices: pd.DataFrame, since: str) -> dict[str, Bar]:
    """Traded bars of one stock from `since` on, with splits, bonus shares and dividends."""
    from psx_predictor.processing.corporate_actions import apply_corporate_actions

    df = prices.copy()
    df["trade_date"] = df["trade_date"].astype(str).str[:10]
    df, _ = apply_corporate_actions(df.sort_values("trade_date").reset_index(drop=True))
    df = df[df["trade_date"].astype(str) >= since]
    bars: dict[str, Bar] = {}
    for row in df.to_dict("records"):
        close = float(row["close"])
        opened = float(row.get("open") or np.nan)
        opened = opened if opened > 0 else close
        traded = float(row.get("volume", 1.0) or 0.0) > 0
        # A day that closed at its limit blocks an order only at the limit price itself: one
        # that opened away from it still traded at the open.
        upper = bool(row.get("is_upper_lock", False)) and opened >= close * 0.999
        lower = bool(row.get("is_lower_lock", False)) and opened <= close * 1.001
        dividend = row.get("dividend_amount")
        bars[str(row["trade_date"])] = Bar(
            open=opened,
            close=close,
            split=float(row.get("split_ratio") or 1.0),
            dividend=0.0 if dividend is None or pd.isna(dividend) else float(dividend),
            no_buy=upper or not traded,
            no_sell=lower or not traded,
        )
    return bars


@dataclass
class Position:
    """Shares of one stock in a paper account."""

    shares: int
    paid: float
    opened: str
    last: float  # last known close


@dataclass
class Replay:
    """Daily values, trades and open positions of the accounts."""

    values: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame


@dataclass
class _Book:
    account: str
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    costs: float = 0.0
    dividends: float = 0.0
    trades: list[dict[str, Any]] = field(default_factory=list)
    values: list[dict[str, Any]] = field(default_factory=list)

    def log(self, day: str, symbol: str, side: str, shares: int, price: float, **more: Any) -> None:
        self.trades.append(
            {
                "session": day,
                "account": self.account,
                "symbol": symbol,
                "side": side,
                "shares": shares,
                "price": price,
                **more,
            }
        )


def replay_account(
    account: str,
    notes: pd.DataFrame,
    bars: dict[str, dict[str, Bar]],
    sessions: Iterable[str],
    start_cash: float = START_CASH,
    cost_model: Optional[TransactionCostModel] = None,
) -> _Book:
    """Carry out one account's notes day by day at real prices."""
    costs = cost_model or TransactionCostModel()
    book = _Book(account, start_cash)
    plan = [
        (str(r["session"]), set(split_list(r["holds"])), max(int(r["parts"]), 1))
        for r in notes.sort_values("session").to_dict("records")
    ]
    if not plan:
        return book
    step = 0
    for day in (s for s in sessions if s >= plan[0][0]):
        today = {s: b[day] for s, b in bars.items() if day in b}
        if day > plan[0][0]:
            while step + 1 < len(plan) and plan[step + 1][0] < day:
                step += 1
            _, wanted, parts = plan[step]
            _corporate_actions(book, today)
            _sell(book, day, wanted, today, costs)
            _buy(book, day, wanted, today, costs, parts)
        for sym, pos in book.positions.items():
            if sym in today:
                pos.last = today[sym].close
        invested = sum(p.shares * p.last for p in book.positions.values())
        book.values.append(
            {
                "session": day,
                "account": account,
                "value": book.cash + invested,
                "cash": book.cash,
                "stocks": len(book.positions),
                "costs": book.costs,
                "dividends": book.dividends,
            }
        )
    return book


def _corporate_actions(book: _Book, today: dict[str, Bar]) -> None:
    for sym, pos in book.positions.items():
        bar = today.get(sym)
        if bar is None:
            continue
        if bar.dividend > 0:
            book.cash += pos.shares * bar.dividend
            book.dividends += pos.shares * bar.dividend
        if abs(bar.split - 1.0) > 1e-6:
            exact = pos.shares * bar.split
            pos.shares = math.floor(exact + 1e-6)
            book.cash += max(exact - pos.shares, 0.0) * bar.open  # part of a share, in cash
            pos.last /= bar.split


def _sell(
    book: _Book, day: str, wanted: set[str], today: dict[str, Bar], costs: TransactionCostModel
) -> None:
    for sym in sorted(set(book.positions) - wanted):
        bar = today.get(sym)
        if bar is None or bar.no_sell:
            continue
        pos = book.positions.pop(sym)
        gross = pos.shares * bar.open
        fee = costs.compute_cost(gross)
        book.cash += gross - fee
        book.costs += fee
        book.log(day, sym, "SELL", pos.shares, bar.open, cost=fee, profit=gross - fee - pos.paid)


def _buy(
    book: _Book,
    day: str,
    wanted: set[str],
    today: dict[str, Bar],
    costs: TransactionCostModel,
    parts: int,
) -> None:
    at_open = sum(
        p.shares * (today[s].open if s in today else p.last) for s, p in book.positions.items()
    )
    part = (book.cash + at_open) / parts
    for sym in sorted(wanted - set(book.positions)):
        bar = today.get(sym)
        if bar is None or bar.no_buy or bar.open <= 0:
            continue
        shares = int(min(part, book.cash) // (bar.open * (1.0 + costs.total_one_way_pct)))
        if shares < 1:
            continue
        gross = shares * bar.open
        fee = costs.compute_cost(gross)
        book.cash -= gross + fee
        book.costs += fee
        book.positions[sym] = Position(shares, gross + fee, day, bar.open)
        book.log(day, sym, "BUY", shares, bar.open, cost=fee, profit=np.nan)


def replay(
    decisions: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    sessions: Iterable[str],
    start_cash: float = START_CASH,
) -> Replay:
    """Values, trades and positions of every account from the notes and the real prices."""
    if decisions.empty:
        return Replay(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    since = str(decisions["session"].min())
    days = [s for s in sessions if s >= since]
    bars = {s: day_bars(df, since) for s, df in prices.items()}
    values: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    positions: list[dict[str, Any]] = []
    for key, notes in decisions.groupby("account", sort=False):
        book = replay_account(str(key), notes, bars, days, start_cash)
        values.extend(book.values)
        trades.extend(book.trades)
        positions.extend(
            {
                "account": key,
                "symbol": sym,
                "shares": p.shares,
                "paid": p.paid,
                "opened": p.opened,
                "price": p.last,
                "value": p.shares * p.last,
            }
            for sym, p in sorted(book.positions.items())
        )
    return Replay(pd.DataFrame(values), pd.DataFrame(trades), pd.DataFrame(positions))


def summarize(result: Replay) -> pd.DataFrame:
    """One row per account, best result first.

    `vs_hold` is the lead over holding all stocks since the account started, and `t` that
    lead's daily average in standard errors.
    """
    if result.values.empty:
        return pd.DataFrame()
    table = result.values.pivot(index="session", columns="account", values="value").sort_index()
    daily = table.pct_change(fill_method=None)
    rows: list[dict[str, Any]] = []
    for key in table.columns:
        series = table[key].dropna()
        if series.empty:
            continue
        own = result.values[result.values["account"] == key]
        last = own.iloc[-1]
        share = 1.0 - own["cash"].astype(float) / own["value"].astype(float)
        base = table[HOLD_ALL].reindex(series.index) if HOLD_ALL in table else None
        gain = float(series.iloc[-1] / series.iloc[0] - 1.0)
        lead = t = None
        if base is not None and key != HOLD_ALL and base.notna().all():
            lead = gain - float(base.iloc[-1] / base.iloc[0] - 1.0)
            diff = (daily[key] - daily[HOLD_ALL]).reindex(series.index[1:]).dropna()
            spread = float(diff.std(ddof=1)) if len(diff) > 4 else 0.0
            t = float(diff.mean() / (spread / math.sqrt(len(diff)))) if spread > 0 else None
        done = result.trades[result.trades["account"] == key] if len(result.trades) else None
        rows.append(
            {
                "key": key,
                "account": ACCOUNTS[key].name if key in ACCOUNTS else key,
                "value": float(series.iloc[-1]),
                "gain": gain,
                "vs_hold": lead,
                "t": t,
                "max_fall": float((series / series.cummax() - 1.0).min()),
                "invested": float(share.iloc[-1]),
                "avg_invested": float(share.iloc[1:].mean()) if len(share) > 1 else 0.0,
                "stocks": int(last["stocks"]),
                "trades": 0 if done is None else len(done),
                "costs": float(last["costs"]),
                "sessions": len(series) - 1,
                "since": str(series.index[0]),
            }
        )
    return pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True)


def verdict(row: Any) -> str:
    """What an account's result says so far, in plain words."""
    if row["key"] == HOLD_ALL:
        return "The one to beat"
    if row["sessions"] < MIN_SESSIONS_FOR_VERDICT:
        return "Too early to tell"
    lead, t = row["vs_hold"], row["t"]
    if lead is None or pd.isna(lead) or lead <= 0:
        return "Not better than holding"
    if t is None or pd.isna(t) or t < MIN_T_FOR_VERDICT:
        return "Ahead, could be luck"
    return "Ahead by more than luck"


FILES = ("values", "trades", "positions")


def save_replay(storage_paths: dict[str, Path], result: Replay) -> None:
    """Keep the results for the dashboard; they are rebuilt on every update."""
    folder = paper_dir(storage_paths)
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        write_parquet_atomic(getattr(result, name), folder / f"{name}.parquet")


def load_replay(storage_paths: dict[str, Path]) -> Replay:
    """The results of the last update; empty frames before the first one."""
    folder = paper_dir(storage_paths)
    frames = {
        name: read_parquet(folder / f"{name}.parquet")
        if (folder / f"{name}.parquet").exists()
        else pd.DataFrame()
        for name in FILES
    }
    return Replay(**frames)


def held_symbols(storage_paths: dict[str, Path]) -> list[str]:
    """Stocks some paper account owns now, so their prices are still needed."""
    held = load_replay(storage_paths).positions
    return sorted(held["symbol"].unique()) if not held.empty else []


@dataclass
class PaperUpdate:
    """Outcome of one paper trading update."""

    result: Replay
    decisions: pd.DataFrame
    new_sessions: list[str]
    note: str


def update_paper(
    storage_paths: dict[str, Path],
    symbols: Iterable[str],
    now: Optional[dt.datetime] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> PaperUpdate:
    """Write the notes for new sessions, then work out all accounts again."""
    followed = list(symbols)
    done = update_decisions(
        storage_paths, load_inputs(storage_paths, followed), now=now, progress=progress
    )
    if done.decisions.empty:
        return PaperUpdate(load_replay(storage_paths), done.decisions, [], done.note)
    result = rebuild(storage_paths, done.decisions)
    return PaperUpdate(result, done.decisions, done.new_sessions, done.note)


def rebuild(storage_paths: dict[str, Path], decisions: Optional[pd.DataFrame] = None) -> Replay:
    """Work out all accounts from the saved notes and the stored prices, and save them."""
    notes = load_decisions(storage_paths) if decisions is None else decisions
    named = {s for text in notes["stocks"] for s in split_list(text)}
    prices = {
        s: read_parquet(f)
        for s in sorted(named)
        if (f := storage_paths["processed_prices"] / f"{s}.parquet").exists()
    }
    current = split_list(notes.sort_values("session")["stocks"].iloc[-1])
    sessions = market_sessions({s: prices[s] for s in current if s in prices})
    result = replay(notes, prices, sessions)
    save_replay(storage_paths, result)
    return result
