"""Tests for recorded corporate actions (bonus issues, splits, dividends) and period splits."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psx_predictor.backtesting.periods import default_split_date, period_stats, split_summary
from psx_predictor.processing.corporate_actions import apply_corporate_actions
from psx_predictor.processing.known_actions import (
    load_known_actions,
    parse_manual_actions,
    save_actions,
    yahoo_actions_frame,
)


def _prices(close: list[float], opens: list[float] | None = None) -> pd.DataFrame:
    c = np.asarray(close, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else c
    n = len(c)
    return pd.DataFrame(
        {
            "symbol": "FCCL",
            "trade_date": pd.bdate_range("2024-01-01", periods=n).date,
            "open": o,
            "high": np.maximum(o, c) * 1.01,
            "low": np.minimum(o, c) * 0.99,
            "close": c,
            "adjusted_close": c,
            "volume": np.full(n, 1000.0),
            "dividend_amount": 0.0,
            "split_ratio": 1.0,
        }
    )


def _known(rows: list[tuple[str, str, float, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "FCCL",
                "ex_date": dt.date.fromisoformat(day),
                "kind": kind,
                "value": value,
                "basis": basis,
                "source": "test",
            }
            for day, kind, value, basis in rows
        ]
    )


def _bonus_series() -> pd.DataFrame:
    # Flat at 110, then a 10% bonus on session 20 (2024-01-29): opens and trades at 100.
    close = [110.0] * 20 + [100.0] * 20
    return _prices(close)


def test_small_bonus_is_pinned_to_its_gap_even_when_recorded_early() -> None:
    df = _bonus_series()
    gap_day = df["trade_date"].iloc[20]
    # Recorded 4 sessions before the real ex-date, like Yahoo's dates often are.
    known = _known([(str(df["trade_date"].iloc[16]), "split", 1.1, "")])
    out, events = apply_corporate_actions(df, known=known)
    assert events == [(gap_day, 1.1)]
    assert out.loc[20, "split_ratio"] == pytest.approx(1.1)
    # Adjusted prices are flat across the bonus: no fake 9% crash.
    assert out["adjusted_close"].pct_change().abs().max() < 1e-6


def test_recorded_actions_apply_once() -> None:
    df = _bonus_series()
    known = _known([("2024-01-29", "split", 1.1, ""), ("2024-02-12", "dividend", 2.0, "raw")])
    once, _ = apply_corporate_actions(df, known=known)
    twice, events = apply_corporate_actions(once, known=known)
    assert events == []
    assert twice.attrs["dividends_set"] == 0
    np.testing.assert_allclose(twice["adjusted_close"], once["adjusted_close"])


def test_ten_percent_bonus_is_not_inferred_without_a_record() -> None:
    out, events = apply_corporate_actions(_bonus_series(), known=_known([]).iloc[0:0])
    assert events == []
    assert out["adjusted_close"].iloc[19] == pytest.approx(110.0)


def test_unmatched_split_falls_back_to_recorded_date_with_a_note() -> None:
    df = _prices([100.0] * 40)
    out, events = apply_corporate_actions(df, known=_known([("2024-01-15", "split", 1.1, "")]))
    assert events and events[0][0] == dt.date(2024, 1, 15)
    assert out.attrs["action_notes"]


def test_nearby_stored_ratio_is_replaced_by_the_recorded_one() -> None:
    df = _prices([3537.0] * 20 + [416.0] * 20)
    df.loc[20, "split_ratio"] = 8.504  # stored by an earlier gap inference
    out, events = apply_corporate_actions(df, known=_known([("2024-01-29", "split", 9.0, "")]))
    assert out.loc[20, "split_ratio"] == pytest.approx(9.0)
    assert ((out["split_ratio"] - 1.0).abs() > 1e-4).sum() == 1
    assert events == [(df["trade_date"].iloc[20], 9.0)]
    assert not out.attrs["action_notes"]


def test_current_basis_dividend_is_scaled_back_by_later_splits() -> None:
    # 2:1 split on session 30; a Rs 5 dividend on session 10 shows on Yahoo as 2.5.
    close = [200.0] * 30 + [100.0] * 10
    df = _prices(close)
    known = _known(
        [
            (str(df["trade_date"].iloc[30]), "split", 2.0, ""),
            (str(df["trade_date"].iloc[10]), "dividend", 2.5, "current"),
        ]
    )
    out, _ = apply_corporate_actions(df, known=known)
    assert out.loc[10, "dividend_amount"] == pytest.approx(5.0)
    assert out.attrs["dividends_set"] == 1
    # Before the dividend, prices are scaled by (1 - 5/200) and by the split.
    assert out["adjusted_close"].iloc[0] == pytest.approx(100.0 * (1 - 5 / 200))


def test_implausible_dividend_is_ignored() -> None:
    df = _prices([100.0] * 20)
    out, _ = apply_corporate_actions(df, known=_known([("2024-01-10", "dividend", 60.0, "raw")]))
    assert (out["dividend_amount"] == 0).all()


def test_parse_manual_actions() -> None:
    table = parse_manual_actions(
        {
            "actions": [
                {"symbol": "gal", "ex_date": "2024-10-20", "bonus": 10},
                {"symbol": "LUCK", "ex_date": "2025-04-28", "split": "5:1"},
                {"symbol": "HUBC", "ex_date": "2025-10-10", "dividend": 5},
                {"symbol": "BAD"},
            ]
        }
    )
    assert list(table["symbol"]) == ["GAL", "LUCK", "HUBC"]
    assert list(table["value"]) == pytest.approx([1.1, 5.0, 5.0])
    assert list(table["kind"]) == ["split", "split", "dividend"]
    assert table["basis"].iloc[2] == "raw"


def test_manual_rows_replace_nearby_fetched_rows(tmp_path: Path) -> None:
    fetched = yahoo_actions_frame(
        "FCCL",
        pd.Series({pd.Timestamp("2022-10-13"): 1.125}),
        pd.Series({pd.Timestamp("2024-10-04"): 1.0, pd.Timestamp("2025-09-22"): 1.25}),
    )
    save_actions(fetched, tmp_path, replace_symbols=["FCCL"])
    manual = tmp_path / "manual.yaml"
    manual.write_text(
        "actions:\n  - {symbol: FCCL, ex_date: 2024-10-08, dividend: 1.5}\n", encoding="utf-8"
    )
    acts = load_known_actions("fccl", tmp_path, manual_file=manual)
    divs = acts[acts["kind"] == "dividend"]
    assert list(divs["value"]) == [1.5, 1.25]
    assert set(acts["source"]) == {"yahoo", "manual"}
    assert load_known_actions("OGDC", tmp_path, manual_file=manual).empty


def test_save_actions_replaces_only_named_symbols(tmp_path: Path) -> None:
    a = yahoo_actions_frame(
        "AAA", pd.Series(dtype=float), pd.Series({pd.Timestamp("2024-01-05"): 1.0})
    )
    b = yahoo_actions_frame(
        "BBB", pd.Series(dtype=float), pd.Series({pd.Timestamp("2024-01-05"): 2.0})
    )
    save_actions(pd.concat([a, b]), tmp_path, replace_symbols=["AAA", "BBB"])
    a2 = yahoo_actions_frame(
        "AAA", pd.Series(dtype=float), pd.Series({pd.Timestamp("2024-02-05"): 3.0})
    )
    save_actions(a2, tmp_path, replace_symbols=["AAA"])
    none = tmp_path / "none.yaml"
    assert list(load_known_actions("AAA", tmp_path, manual_file=none)["value"]) == [3.0]
    assert list(load_known_actions("BBB", tmp_path, manual_file=none)["value"]) == [2.0]


# ---------------------------------------------------------------------------- periods


def _curve(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2024-01-01", periods=len(values)).date,
            "total_equity": values,
        }
    )


def test_default_split_date_takes_last_30_percent() -> None:
    days = pd.bdate_range("2024-01-01", periods=100).date
    assert default_split_date(days) == days[70]
    assert default_split_date(days[:5]) is None


def test_period_stats_measures_from_the_close_before_the_period() -> None:
    curve = _curve([100.0, 110.0, 99.0, 121.0])
    later = period_stats(curve, curve["trade_date"].iloc[2], None, 100.0)
    assert later.sessions == 2
    assert later.total_return == pytest.approx(121.0 / 110.0 - 1.0)
    assert later.max_drawdown == pytest.approx(99.0 / 110.0 - 1.0)


def test_split_summary_compares_with_buy_and_hold() -> None:
    strat = _curve([100.0] * 70 + [100.0 + i for i in range(30)])
    bench = _curve([100.0 + i for i in range(100)])
    entries = [strat["trade_date"].iloc[5], strat["trade_date"].iloc[80]]
    p = split_summary(strat, bench, 100.0, trade_entry_dates=entries)
    assert p["split_date"] == strat["trade_date"].iloc[70]
    assert p["early_return"] == pytest.approx(0.0)
    assert p["later_return"] == pytest.approx(129.0 / 100.0 - 1.0)
    assert p["later_bh_return"] == pytest.approx(199.0 / 169.0 - 1.0)
    assert p["later_beats_bh"] is True
    assert (p["early_trades"], p["later_trades"]) == (1, 1)
