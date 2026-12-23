"""Paper trading: decisions are frozen at the open, money follows real prices."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psx_predictor.backtesting.simulator import TransactionCostModel
from psx_predictor.news.calendar import PSXMarketCalendar
from psx_predictor.paper import accounts as acc
from psx_predictor.paper import decisions as dec
from psx_predictor.scheduler.jobs import DailyPipelineStep
from psx_predictor.scheduler.runner import DailyPipelineRunner
from psx_predictor.storage.parquet_io import write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

FEE = TransactionCostModel().total_one_way_pct
UTC = dt.timezone.utc


def _notes(plan: dict[str, str], stocks: str = "AAA,BBB", account: str = "macd") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session": day,
                "account": account,
                "holds": holds,
                "stocks": stocks,
                "parts": len(stocks.split(",")),
                "renewed": "",
                "decided_at": "",
                "on_time": True,
            }
            for day, holds in plan.items()
        ]
    )


def test_orders_fill_at_the_next_open_with_costs() -> None:
    bars = {
        "AAA": {
            "2026-12-01": acc.Bar(100, 100),
            "2026-12-02": acc.Bar(110, 120),
            "2026-12-03": acc.Bar(130, 90),
        }
    }
    days = ["2026-12-01", "2026-12-02", "2026-12-03"]
    book = acc.replay_account("macd", _notes({days[0]: "AAA", days[1]: ""}), bars, days, 1000.0)
    buy, sell = book.trades
    # Half of the money (two stocks followed), at the opening price of the day after the note.
    assert (buy["session"], buy["price"], buy["shares"]) == (days[1], 110, 4)
    assert (sell["session"], sell["price"]) == (days[2], 130)
    assert sell["profit"] == pytest.approx(4 * 130 * (1 - FEE) - 4 * 110 * (1 + FEE))
    values = [v["value"] for v in book.values]
    assert values[0] == 1000.0
    assert values[1] == pytest.approx(1000 - 440 * (1 + FEE) + 4 * 120)
    assert values[2] == pytest.approx(1000 + sell["profit"])


def test_bonus_shares_and_dividends_reach_the_account() -> None:
    bars = {
        "AAA": {
            "d1": acc.Bar(100, 100),
            "d2": acc.Bar(100, 100),
            "d3": acc.Bar(76, 76, split=1.25, dividend=5.0),
        }
    }
    book = acc.replay_account(
        "macd", _notes({"d1": "AAA"}, stocks="AAA"), bars, ["d1", "d2", "d3"], 1000.0
    )
    # 9 shares: 45 in dividends on the old shares, then 11.25 shares, the quarter in cash.
    assert book.positions["AAA"].shares == 11
    assert book.dividends == 45.0
    assert book.values[-1]["value"] == pytest.approx(
        1000 - 900 * (1 + FEE) + 45 + 11 * 76 + 0.25 * 76
    )


def test_locked_or_untraded_stocks_are_tried_again() -> None:
    bars = {
        "AAA": {
            "d1": acc.Bar(100, 100),
            "d2": acc.Bar(110, 110, no_buy=True),
            "d3": acc.Bar(111, 111),
            "d4": acc.Bar(100, 100, no_sell=True),
            "d5": acc.Bar(99, 99),
        }
    }
    days = ["d1", "d2", "d3", "d4", "d5"]
    book = acc.replay_account("macd", _notes({"d1": "AAA", "d3": ""}, "AAA"), bars, days, 1000.0)
    assert [(t["side"], t["session"]) for t in book.trades] == [("BUY", "d3"), ("SELL", "d5")]


def _prices(n: int = 260, seed: int = 1, end: str = "2026-12-23") -> pd.DataFrame:
    cal = PSXMarketCalendar()
    days: list[dt.date] = []
    day = dt.date.fromisoformat(end)
    while len(days) < n:
        days.append(day)
        day = cal.previous_trading_day(day)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, 0.012, n)))
    return pd.DataFrame(
        {
            "trade_date": [d.isoformat() for d in reversed(days)],
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 100_000,
        }
    )


def _call(symbol: str, signal: str, made: str, target: str = "2026-12-24") -> dict[str, object]:
    return {
        "prediction_id": f"{symbol}{made}",
        "symbol": symbol,
        "generated_at": made,
        "target_date": target,
        "up_probability": 0.5,
        "signal": signal,
        "realized_outcome": None,
        "is_correct": None,
    }


def _inputs(preds: pd.DataFrame, end: str = "2026-12-23") -> dec.DecisionInputs:
    prices = {s: _prices(seed=i, end=end) for i, s in enumerate(("AAA", "BBB", "CCC"))}
    return dec.DecisionInputs(prices, preds, pd.DataFrame())


def _holds(frame: pd.DataFrame, session: str, account: str) -> str:
    row = frame[(frame["session"] == session) & (frame["account"] == account)]
    return str(row["holds"].iloc[0])


EVENING = dt.datetime(2026, 12, 23, 13, 0, tzinfo=UTC)  # 18:00 PKT, after the close


def test_notes_can_be_renewed_until_the_open_and_never_after(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    first = pd.DataFrame([_call("AAA", "BUY", "2026-12-23T12:00:00+00:00")])
    done = dec.update_decisions(paths, _inputs(first), now=EVENING)
    assert done.new_sessions == ["2026-12-23"]
    assert set(done.decisions["account"]) == set(dec.ACCOUNTS)
    assert _holds(done.decisions, "2026-12-23", dec.FORECAST) == "AAA"
    assert _holds(done.decisions, "2026-12-23", dec.HOLD_ALL) == "AAA,BBB,CCC"
    assert done.decisions["on_time"].all()

    second = pd.DataFrame([_call("BBB", "BUY", "2026-12-23T14:00:00+00:00")])
    renewed = dec.update_decisions(
        paths, _inputs(second), now=EVENING + dt.timedelta(hours=3)
    ).decisions
    assert _holds(renewed, "2026-12-23", dec.FORECAST) == "BBB"
    assert len(renewed) == len(dec.ACCOUNTS)

    after_open = dt.datetime(2026, 12, 24, 6, 0, tzinfo=UTC)  # 11:00 PKT
    frozen = dec.update_decisions(paths, _inputs(first), now=after_open)
    assert frozen.new_sessions == []
    assert _holds(frozen.decisions, "2026-12-23", dec.FORECAST) == "BBB"


def test_an_account_never_starts_with_a_day_that_already_opened(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    late = dt.datetime(2026, 12, 24, 6, 0, tzinfo=UTC)
    done = dec.update_decisions(paths, _inputs(pd.DataFrame()), now=late)
    assert done.decisions.empty
    assert "next daily run" in done.note


def test_missed_sessions_are_filled_but_forecasts_are_not_made_up(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    monday = dt.datetime(2026, 12, 21, 13, 0, tzinfo=UTC)
    calls = pd.DataFrame(
        [
            _call("AAA", "BUY", "2026-12-21T12:00:00+00:00", "2026-12-22"),
            # Made after the session had opened: must not count.
            _call("AAA", "SELL", "2026-12-23T12:00:00+00:00", "2026-12-23"),
            _call("CCC", "BUY", "2026-12-23T12:00:00+00:00", "2026-12-24"),
        ]
    )
    dec.update_decisions(paths, _inputs(calls, end="2026-12-21"), now=monday)
    done = dec.update_decisions(paths, _inputs(calls), now=EVENING)
    assert done.new_sessions == ["2026-12-22", "2026-12-23"]
    late = done.decisions[done.decisions["session"] == "2026-12-22"]
    assert not late["on_time"].any()
    assert _holds(done.decisions, "2026-12-22", dec.FORECAST) == "AAA"
    assert _holds(done.decisions, "2026-12-23", dec.FORECAST) == "AAA,CCC"


def test_ten_day_picks_stay_for_ten_sessions(tmp_path: Path) -> None:
    prices = {f"S{i}": _prices(seed=i) for i in range(8)}
    days = dec.market_sessions(prices)[-12:]
    ranks = pd.DataFrame(
        [
            {
                "session": day,
                "symbol": f"S{(i + n) % 8}",
                "chance": 0.6 - i / 100,
                "rank": i + 1,
                "stocks": 8,
                "made_at": f"{day}T13:00:00+00:00",
            }
            for n, day in enumerate(days)
            for i in range(8)
        ]
    )
    # The ranking due on the renewal day was made too late, so the picks wait one more day.
    ranks.loc[ranks["session"] == days[10], "made_at"] = f"{days[11]}T09:00:00+00:00"
    rules = dec.Rules(dec.DecisionInputs(prices, pd.DataFrame(), pd.DataFrame(), ranks))
    wish = dec.Wish()
    seen = []
    for day in days:
        wish = rules.decide(dec.TEN_DAY, day, wish)
        seen.append(sorted(wish.holds))
    assert all(picks == ["S0", "S1", "S2", "S3", "S4"] for picks in seen[:11])
    assert seen[11] == sorted(f"S{(i + 11) % 8}" for i in range(5))
    assert wish.renewed == days[11]


def test_update_saves_results_and_a_summary(tmp_path: Path) -> None:
    paths = ensure_directories(tmp_path)
    symbols = ["AAA", "BBB", "CCC"]
    for i, sym in enumerate(symbols):
        write_parquet_atomic(
            _prices(seed=i, end="2026-12-22"), paths["processed_prices"] / f"{sym}.parquet"
        )
    acc.update_paper(paths, symbols, now=EVENING - dt.timedelta(days=1))
    for i, sym in enumerate(symbols):
        old = _prices(seed=i, end="2026-12-22")
        extra = old.tail(1).assign(trade_date="2026-12-23", close=old["close"].iloc[-1] * 1.02)
        write_parquet_atomic(
            pd.concat([old, extra], ignore_index=True),
            paths["processed_prices"] / f"{sym}.parquet",
        )
    acc.update_paper(paths, symbols, now=EVENING)
    result = acc.load_replay(paths)
    assert sorted(result.values["session"].unique()) == ["2026-12-22", "2026-12-23"]
    assert acc.held_symbols(paths) == symbols
    table = acc.summarize(result).set_index("key")
    hold = table.loc[dec.HOLD_ALL]
    assert hold["trades"] == 3 and hold["gain"] > 0.015
    assert acc.verdict(table.reset_index().query("key == 'macd'").iloc[0]) == "Too early to tell"
    cash = table.loc["rsi_pattern"]
    if cash["trades"] == 0:
        assert cash["vs_hold"] == pytest.approx(-hold["gain"])


def test_daily_run_updates_the_accounts_only_for_all_stocks(tmp_path: Path) -> None:
    runner = DailyPipelineRunner(data_dir=tmp_path)
    report = runner.run_daily_pipeline(
        symbols=["OGDC"], only_steps=[DailyPipelineStep.PAPER_TRADING]
    )
    assert report is not None and report.success
    assert "needs all followed stocks" in report.tasks[0].message
