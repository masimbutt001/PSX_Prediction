"""What each paper account wants to own, written down before the market opens.

After each session every account notes which stocks it wants to hold at the next open. These
notes (`data/paper/decisions.parquet`) are the only thing that is kept: a note may be
replaced until the next session opens, and never after that. The money side is always worked
out again from the notes and the real prices (see `paper.accounts`), so a dividend that is
reported late still counts, but no decision can be improved afterwards.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from loguru import logger

from psx_predictor.backtesting.strategies import STRATEGIES, prepare_frame
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic

FORECAST = "forecast"
SWING = "swing"
TEN_DAY = "ten_day"
HOLD_ALL = "hold_all"

# The ten-day account owns this many stocks and chooses again after this many sessions.
TEN_DAY_PICKS = 5
TEN_DAY_SESSIONS = 10

# `parts`: into how many equal parts the account splits its money. `renewed`: the session after
# which the picks were last chosen, only for the ten-day account.
COLUMNS = ["session", "account", "holds", "stocks", "parts", "renewed", "decided_at", "on_time"]


@dataclass(frozen=True)
class Account:
    """One paper account and the rule it follows."""

    key: str
    name: str
    rule: str


ACCOUNTS: dict[str, Account] = {
    a.key: a
    for a in (
        Account(
            FORECAST,
            "Daily forecasts",
            "Own the stocks with a BUY forecast, sell on a SELL forecast, keep on HOLD.",
        ),
        Account(
            TEN_DAY,
            "Ten-day picks (experiment)",
            f"Own the {TEN_DAY_PICKS} stocks the model ranks best for the next ten sessions and "
            f"choose again after {TEN_DAY_SESSIONS} sessions.",
        ),
        Account(
            SWING,
            "Swing strategy",
            "Buy pullbacks in an uptrend, sell on the stop, the target or a weak trend.",
        ),
        *(Account(s.key, s.name, s.description) for s in STRATEGIES.values()),
        Account(
            HOLD_ALL,
            "Hold all KMI-30 stocks",
            "Own every followed stock in equal parts. The other accounts should beat this.",
        ),
    )
}


def paper_dir(storage_paths: dict[str, Path]) -> Path:
    """Folder of the paper accounts."""
    return storage_paths["root"] / "paper"


def split_list(text: Any) -> list[str]:
    """'FFC,OGDC' -> ['FFC', 'OGDC']."""
    return [s for s in str(text or "").split(",") if s]


def load_decisions(storage_paths: dict[str, Path]) -> pd.DataFrame:
    """All notes, oldest first; empty before the first one."""
    f = paper_dir(storage_paths) / "decisions.parquet"
    return read_parquet(f) if f.exists() else pd.DataFrame(columns=COLUMNS)


def market_sessions(prices: dict[str, pd.DataFrame]) -> list[str]:
    """Days on which at least half of the stocks have a price, oldest first."""
    days = [pd.Series(df["trade_date"].astype(str).str[:10].unique()) for df in prices.values()]
    if not days:
        return []
    counts = pd.concat(days).value_counts()
    return sorted(counts[counts >= len(prices) / 2].index)


@dataclass
class DecisionInputs:
    """Everything the rules read. `prices` are the stored daily bars per stock."""

    prices: dict[str, pd.DataFrame]
    predictions: pd.DataFrame
    news: pd.DataFrame
    outlook: pd.DataFrame = field(default_factory=pd.DataFrame)  # saved ten-day rankings
    market: Optional[pd.Series] = None  # KSE-100 above its average, for the swing rule


def _forecast_calls(
    preds: pd.DataFrame, target: str, calendar: PSXMarketCalendar
) -> dict[str, str]:
    """BUY, HOLD or SELL per stock for one session, only calls made before it opened."""
    from psx_predictor.predictions.track_record import fair_calls

    if preds.empty or "target_date" not in preds.columns:
        return {}
    due = preds[preds["target_date"].astype(str).str[:10] == target]
    if due.empty:
        return {}
    calls = fair_calls(due, calendar)
    calls = calls[calls["on_time"]]
    return dict(zip(calls["symbol"], calls["signal"].astype(str).str.upper(), strict=True))


@dataclass
class Wish:
    """What an account wants to own, and when its picks were last chosen."""

    holds: set[str] = field(default_factory=set)
    renewed: str = ""


class Rules:
    """Works out what each account wants to hold after a given session."""

    def __init__(self, inputs: DecisionInputs, calendar: Optional[PSXMarketCalendar] = None):
        self.inputs = inputs
        self.calendar = calendar or PSXMarketCalendar()
        self._sessions = market_sessions(inputs.prices)
        self._signals: dict[str, pd.DataFrame] = {}
        for sym, prices in inputs.prices.items():
            try:
                self._signals[sym] = _rule_signals(prices)
            except (ValueError, KeyError) as exc:
                logger.warning(f"Paper trading: no rule signals for {sym}: {exc}")

    def decide(self, account: str, session: str, before: Wish) -> Wish:
        """The account's wish for the open after `session`."""
        if account == TEN_DAY:
            return self._ten_day(session, before)
        return Wish(self.holds(account, session, before.holds))

    def _ten_day(self, session: str, before: Wish) -> Wish:
        from psx_predictor.predictions.shared_live import latest_outlook

        keep = Wish(before.holds & set(self.inputs.prices), before.renewed)
        if before.renewed:
            waited = sum(before.renewed < s <= session for s in self._sessions)
            if waited < TEN_DAY_SESSIONS:
                return keep
        opens = self.calendar.open_time(
            self.calendar.next_trading_day(dt.date.fromisoformat(session))
        )
        ranking = latest_outlook(self.inputs.outlook, session, before=opens)
        if ranking.empty:  # not ranked in time: keep the stocks and choose the next evening
            return keep
        ranked = ranking[ranking["symbol"].isin(self.inputs.prices)]
        return Wish(set(ranked.head(TEN_DAY_PICKS)["symbol"]), session)

    def holds(self, account: str, session: str, before: set[str]) -> set[str]:
        """Stocks to own at the open after `session`. `before` is what the account wanted
        until now: a stock without a new signal keeps its state."""
        stocks = set(self.inputs.prices)
        if account == HOLD_ALL:
            return stocks
        if account == FORECAST:
            target = self.calendar.next_trading_day(dt.date.fromisoformat(session))
            calls = _forecast_calls(self.inputs.predictions, target.isoformat(), self.calendar)
            keep = {s for s in before & stocks if calls.get(s, "HOLD") != "SELL"}
            return keep | {s for s, c in calls.items() if c == "BUY" and s in stocks}
        if account == SWING:
            return {s for s in stocks if self._swing(s, session, s in before)}
        out: set[str] = set()
        for sym in stocks:
            table = self._signals.get(sym)
            if table is None or session not in table.index:
                wanted = sym in before
            else:
                wanted = bool(table.at[session, account] > 0.5)
            if wanted:
                out.add(sym)
        return out

    def _swing(self, symbol: str, session: str, before: bool) -> bool:
        from psx_predictor.backtesting.swing import blackout_windows_from_news, run_swing_backtest

        prices = self.inputs.prices[symbol]
        known = prices[prices["trade_date"].astype(str).str[:10] <= session]
        if known.empty or str(known["trade_date"].iloc[-1])[:10] != session:
            return before
        try:
            result = run_swing_backtest(
                known,
                symbol,
                blackout_windows=blackout_windows_from_news(self.inputs.news, symbol),
                market_filter=self.inputs.market,
            )
        except ValueError:  # not enough history for the 200-session average yet
            return False
        return result.holds_next


def _rule_signals(prices: pd.DataFrame) -> pd.DataFrame:
    """Position (1 or 0) each library rule wants after every session of one stock."""
    frame = prepare_frame(prices)
    table = {
        key: np.nan_to_num(np.asarray(s.signals(frame), dtype=float), nan=0.0)
        for key, s in STRATEGIES.items()
    }
    return pd.DataFrame(table, index=[d.isoformat() for d in frame["trade_date"]])


@dataclass
class DecisionUpdate:
    """Result of one update of the notes."""

    decisions: pd.DataFrame
    new_sessions: list[str]
    note: str


def update_decisions(
    storage_paths: dict[str, Path],
    inputs: DecisionInputs,
    now: Optional[dt.datetime] = None,
    calendar: Optional[PSXMarketCalendar] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> DecisionUpdate:
    """Write the notes for every closed session that has none yet.

    The first note is only made while the next session is still ahead, so an account never
    starts with a day whose result is known. Sessions missed while the computer was off are
    filled in with the same rules and marked as not on time; forecasts cannot be made up
    afterwards, so that account keeps what it had.
    """
    cal = calendar or PSXMarketCalendar()
    at = now or dt.datetime.now(dt.timezone.utc)
    ledger = load_decisions(storage_paths)
    sessions = market_sessions(inputs.prices)
    if not sessions:
        return DecisionUpdate(ledger, [], "No prices yet.")

    def still_open(session: str) -> bool:
        return at < cal.open_time(cal.next_trading_day(dt.date.fromisoformat(session)))

    last = sessions[-1]
    if ledger.empty:
        if not still_open(last):
            return DecisionUpdate(
                ledger, [], "Paper trading starts with the next daily run, after the close."
            )
        todo = [last]
    else:
        newest = str(ledger["session"].max())
        todo = [s for s in sessions if s > newest]
        if newest == last and still_open(last):
            todo = [last]  # the market has not opened since: the note may be renewed
    if not todo:
        return DecisionUpdate(ledger, [], "Nothing new since the last session.")

    ledger = ledger[~ledger["session"].isin(todo)]
    rules = Rules(inputs, cal)
    stocks = ",".join(sorted(inputs.prices))
    wanted = _last_wishes(ledger)
    rows: list[dict[str, Any]] = []
    for session in todo:
        if progress is not None:
            progress(session)
        for key in ACCOUNTS:
            wanted[key] = rules.decide(key, session, wanted.get(key, Wish()))
            rows.append(
                {
                    "session": session,
                    "account": key,
                    "holds": ",".join(sorted(wanted[key].holds)),
                    "stocks": stocks,
                    "parts": TEN_DAY_PICKS if key == TEN_DAY else len(inputs.prices),
                    "renewed": wanted[key].renewed,
                    "decided_at": at.astimezone(dt.timezone.utc).isoformat(),
                    "on_time": still_open(session),
                }
            )
    new = pd.DataFrame(rows, columns=COLUMNS)
    out = new if ledger.empty else pd.concat([ledger, new], ignore_index=True)
    out = out.sort_values(["session", "account"], kind="stable").reset_index(drop=True)
    folder = paper_dir(storage_paths)
    folder.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(out, folder / "decisions.parquet")
    return DecisionUpdate(out, todo, f"Decided {len(todo)} session{'s' if len(todo) > 1 else ''}.")


def _last_wishes(ledger: pd.DataFrame) -> dict[str, Wish]:
    """What each account wanted at its newest note."""
    if ledger.empty:
        return {}
    newest = ledger.sort_values("session").groupby("account").tail(1)
    return {
        str(r["account"]): Wish(set(split_list(r["holds"])), str(r["renewed"] or ""))
        for _, r in newest.iterrows()
    }


def load_inputs(
    storage_paths: dict[str, Path],
    symbols: Iterable[str],
    predictions: Optional[pd.DataFrame] = None,
) -> DecisionInputs:
    """Read prices, forecasts, news and the KSE-100 trend from the data folder."""
    from psx_predictor.backtesting.swing import market_uptrend
    from psx_predictor.predictions.shared_live import load_outlook

    def read(path: Path) -> pd.DataFrame:
        return read_parquet(path) if path.exists() else pd.DataFrame()

    prices = {
        s: df
        for s in symbols
        if not (df := read(storage_paths["processed_prices"] / f"{s}.parquet")).empty
    }
    return DecisionInputs(
        prices=prices,
        predictions=(
            predictions
            if predictions is not None
            else read(storage_paths["predictions"] / "predictions.parquet")
        ),
        news=read(storage_paths["processed_news"] / "news_signals.parquet"),
        outlook=load_outlook(storage_paths),
        market=market_uptrend(read(storage_paths["processed_macro"] / "macro_daily.parquet")),
    )
