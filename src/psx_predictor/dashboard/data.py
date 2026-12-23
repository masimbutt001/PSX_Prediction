"""Data access for the dashboard pages.

Plain functions (no Streamlit calls) so they can be unit tested; the pages wrap the
slow ones in `st.cache_data`.
"""

import datetime
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from psx_predictor.config.schema import AppConfig
from psx_predictor.macro.schemas import MacroIndicatorType
from psx_predictor.news.classifier import ROUTINE_NOTICES
from psx_predictor.news.relevance import OTHER
from psx_predictor.predictions.track_record import fair_calls, scoreboard, scored_calls
from psx_predictor.scheduler.jobs import STEP_LABELS as STEP_LABELS
from psx_predictor.storage.parquet_io import read_parquet

SPARK_SESSIONS = 30


def _date_col(df: pd.DataFrame) -> str:
    return "trade_date" if "trade_date" in df.columns else "date"


def load_prices(paths: dict[str, Path], symbol: str) -> pd.DataFrame:
    """Processed daily prices for `symbol`, oldest first; empty when missing or unreadable."""
    f = paths["processed_prices"] / f"{symbol}.parquet"
    if not f.exists():
        return pd.DataFrame()
    try:
        df = read_parquet(f)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    d = _date_col(df)
    df = df.sort_values(d).reset_index(drop=True)
    df["trade_date"] = pd.to_datetime(df[d]).dt.strftime("%Y-%m-%d")
    return df


def load_predictions(paths: dict[str, Path]) -> pd.DataFrame:
    """All logged predictions, or an empty frame."""
    f = paths["predictions"] / "predictions.parquet"
    if not f.exists():
        return pd.DataFrame()
    try:
        return read_parquet(f)
    except Exception:
        return pd.DataFrame()


def dedupe_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """One prediction per (symbol, target_date): the last one made before the market opened.

    Re-running the daily pipeline logs a second record for the same session; the
    dashboard should count it once. `on_time` is False when every record for the session was
    made after it opened; those are shown but never scored.
    """
    return fair_calls(preds)


def latest_prediction_per_symbol(preds: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Most recent prediction (by target date, then generation time) for each symbol."""
    preds = dedupe_predictions(preds)
    if preds.empty:
        return {}
    latest = preds.sort_values("target_date").groupby("symbol").tail(1)
    return {str(r["symbol"]): r.to_dict() for _, r in latest.iterrows()}


def parse_json(raw: Any) -> dict[str, Any]:
    """Decode a JSON text column value; {} for blanks and bad JSON."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        val = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return val if isinstance(val, dict) else {}


def universe_snapshot(
    cfg: AppConfig,
    paths: dict[str, Path],
    preds: Optional[pd.DataFrame] = None,
    research_stance: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """One row per configured stock: last close, moves, 30-session trend and latest signal."""
    preds = load_predictions(paths) if preds is None else preds
    latest = latest_prediction_per_symbol(preds)
    research_stance = research_stance or {}
    rows: list[dict[str, Any]] = []
    for stock in cfg.stocks:
        df = load_prices(paths, stock.symbol)
        close = chg_1d = chg_5d = None
        last_date = None
        spark: list[float] = []
        if not df.empty:
            closes = df["close"].astype(float)
            close = float(closes.iloc[-1])
            last_date = str(df["trade_date"].iloc[-1])
            if len(closes) >= 2:
                chg_1d = (close / float(closes.iloc[-2]) - 1.0) * 100.0
            if len(closes) >= 6:
                chg_5d = (close / float(closes.iloc[-6]) - 1.0) * 100.0
            spark = [round(float(v), 2) for v in closes.tail(SPARK_SESSIONS)]
        rec = latest.get(stock.symbol, {})
        up = rec.get("up_probability")
        rows.append(
            {
                "symbol": stock.symbol,
                "name": stock.name,
                "sector": stock.sector,
                "last_date": last_date,
                "close": close,
                "chg_1d": chg_1d,
                "chg_5d": chg_5d,
                "trend": spark,
                "signal": str(rec.get("signal", "")) or None,
                "up_prob": float(up) if up is not None and not pd.isna(up) else None,
                "confidence": (
                    float(rec["confidence"])
                    if rec.get("confidence") is not None and not pd.isna(rec["confidence"])
                    else None
                ),
                "target_date": rec.get("target_date"),
                "research": research_stance.get(stock.symbol),
                "has_data": not df.empty,
            }
        )
    return pd.DataFrame(rows)


def resolved_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """Predictions made before the open with a known outcome, plus an `actual_up` 0/1 column."""
    return scored_calls(preds)


def track_record(preds: pd.DataFrame, last_n: Optional[int] = None) -> pd.DataFrame:
    """Scores per symbol over each symbol's last `last_n` scored sessions.

    `calls` counts BUY and SELL calls; `hit_rate` and `rule_rate` (always the same call,
    whichever side did better) are over those calls. `brier` uses every prediction.
    """
    res = resolved_predictions(preds)
    cols = ["symbol", "predictions", "calls", "hit_rate", "rule_rate", "brier", "last_target"]
    if res.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for sym, g in res.sort_values("target_date").groupby("symbol"):
        if last_n:
            g = g.tail(last_n)
        board = scoreboard(g)
        out.append(
            {
                "symbol": sym,
                "predictions": board.scored,
                "calls": board.directional,
                "hit_rate": board.hit_rate if board.hit_rate is not None else np.nan,
                "rule_rate": board.rule_rate if board.rule_rate is not None else np.nan,
                "brier": board.brier,
                "last_target": str(g["target_date"].iloc[-1]),
            }
        )
    return pd.DataFrame(out, columns=cols).sort_values("hit_rate", ascending=False)


def overall_scores(preds: pd.DataFrame, days: Optional[int] = None) -> dict[str, Any]:
    """Scores across all stocks next to the simple rule, optionally for the last `days` days.

    `hit_rate` and `rule_rate` cover the same BUY and SELL calls, so they can be compared.
    """
    res = resolved_predictions(preds)
    if not res.empty and days:
        cutoff = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
        res = res[res["target_date"].astype(str) >= cutoff]
    board = scoreboard(res)
    return {"n": board.scored, **board.to_dict()}


def prediction_history(preds: pd.DataFrame, symbol: str, limit: int = 30) -> pd.DataFrame:
    """Recent predictions for one symbol, newest first, with their outcome when known."""
    preds = dedupe_predictions(preds)
    if preds.empty:
        return pd.DataFrame()
    g = preds[preds["symbol"] == symbol].sort_values("target_date", ascending=False).head(limit)
    rows = []
    for _, r in g.iterrows():
        outcome = r.get("realized_outcome")
        known = outcome is not None and not pd.isna(outcome)
        rows.append(
            {
                "Session": str(r["target_date"]),
                "Signal": str(r.get("signal", "")),
                "Chance of UP": float(r["up_probability"]),
                "Actual move": float(outcome) * 100.0 if known else float("nan"),
                "Result": "Late"
                if not r["on_time"]
                else ("Correct" if bool(r.get("is_correct")) else "Missed")
                if known
                else "Pending",
            }
        )
    return pd.DataFrame(rows)


def call_sessions(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per target session, newest first: how many calls it has and how many are scored.

    Columns: `target_date`, `calls`, `scored`, `correct`, `called_on` (newest generation
    time of that session's calls) and `late` (calls made after that session had opened, which
    are never scored).
    """
    preds = dedupe_predictions(preds)
    cols = ["target_date", "calls", "scored", "correct", "called_on", "late"]
    if preds.empty or "target_date" not in preds.columns:
        return pd.DataFrame(columns=cols)
    df = preds.copy()
    df["target_date"] = df["target_date"].astype(str)
    outcome = (
        df["realized_outcome"] if "realized_outcome" in df.columns else pd.Series(np.nan, df.index)
    )
    df["_scored"] = outcome.notna() & df["on_time"]
    df["_correct"] = df["_scored"] & (
        df["is_correct"].fillna(False).astype(bool) if "is_correct" in df.columns else False
    )
    gen = df["generated_at"] if "generated_at" in df.columns else pd.Series("", df.index)
    df["_gen"] = gen.astype(str)
    df["_late"] = ~df["on_time"]
    out = (
        df.groupby("target_date")
        .agg(
            calls=("symbol", "size"),
            scored=("_scored", "sum"),
            correct=("_correct", "sum"),
            called_on=("_gen", "max"),
            late=("_late", "sum"),
        )
        .reset_index()
        .sort_values("target_date", ascending=False)
        .reset_index(drop=True)
    )
    counts = ["calls", "scored", "correct", "late"]
    out[counts] = out[counts].astype(int)
    return out[cols]


def latest_scored_session(sessions: pd.DataFrame) -> Optional[str]:
    """Newest target session with at least one scored call, else the newest session."""
    if sessions.empty:
        return None
    scored = sessions[sessions["scored"] > 0]
    row = scored.iloc[0] if not scored.empty else sessions.iloc[0]
    return str(row["target_date"])


def _closes_around(prices: pd.DataFrame, target: str) -> tuple[float, float]:
    """(previous close, close) for the `target` session; NaN when the session is missing."""
    nan = float("nan")
    if prices is None or prices.empty or "close" not in prices.columns:
        return nan, nan
    d = _date_col(prices)
    dates = prices[d].astype(str).str[:10].tolist()
    if target not in dates:
        return nan, nan
    i = dates.index(target)
    close = float(prices["close"].iloc[i])
    prev = float(prices["close"].iloc[i - 1]) if i > 0 else nan
    return prev, close


def session_calls(
    preds: pd.DataFrame,
    target_date: str,
    prices: Optional[Callable[[str], pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Every call made for `target_date` next to what the stock really did that session.

    The result follows the audit's rules: BUY is right when the close is higher than the
    previous close, SELL when it is flat or lower, HOLD when the move is within 0.75%.
    `prices(symbol)` returns that stock's price history and fills the two close columns.
    A call made after the session had opened is "Late" and does not count.
    Rows come right first, then wrong, then pending, then late, each sorted by stock.
    """
    cols = [
        "Stock",
        "Call",
        "Chance of UP",
        "Previous close",
        "Close",
        "Actual move",
        "Went",
        "Result",
    ]
    preds = dedupe_predictions(preds)
    if preds.empty:
        return pd.DataFrame(columns=cols)
    g = preds[preds["target_date"].astype(str) == str(target_date)]
    rows = []
    for _, r in g.iterrows():
        sym = str(r["symbol"])
        outcome = r.get("realized_outcome")
        known = outcome is not None and not pd.isna(outcome)
        nan = float("nan")
        prev, close = _closes_around(prices(sym), str(target_date)) if prices else (nan, nan)
        move = float(outcome) if known else float("nan")
        if known:
            went = "Up" if move > 0 else "Down" if move < 0 else "Flat"
            result = "Right" if bool(r.get("is_correct")) else "Wrong"
        else:
            went, result = "Not closed yet", "Pending"
        if not r["on_time"]:
            result = "Late"
        rows.append(
            {
                "Stock": sym,
                "Call": str(r.get("signal", "")).upper(),
                "Chance of UP": float(r["up_probability"]),
                "Previous close": prev,
                "Close": close if known else float("nan"),
                "Actual move": move * 100.0 if known else float("nan"),
                "Went": went,
                "Result": result,
            }
        )
    out = pd.DataFrame(rows, columns=cols)
    if out.empty:
        return out
    order = {"Right": 0, "Wrong": 1, "Pending": 2, "Late": 3}
    out["_o"] = out["Result"].map(order)
    return out.sort_values(["_o", "Stock"]).drop(columns="_o").reset_index(drop=True)


def read_pipeline_runs(log_file: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Newest-first entries from data/pipeline.log (one JSON run report per line)."""
    if not log_file.exists():
        return []
    runs: list[dict[str, Any]] = []
    for line in log_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and "started_at" in entry:
            runs.append(entry)
    runs.sort(key=lambda r: str(r.get("started_at", "")), reverse=True)
    return runs[:limit]


def latest_live_run(runs: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Most recent run that was not a dry run."""
    return next((r for r in runs if not r.get("dry_run")), None)


def stale_symbols(snapshot: pd.DataFrame) -> list[str]:
    """Symbols whose last price is older than the newest price in the universe, or missing."""
    if snapshot.empty:
        return []
    newest = snapshot["last_date"].dropna().max() if snapshot["last_date"].notna().any() else None
    out = []
    for _, r in snapshot.iterrows():
        if (
            r["last_date"] is None
            or pd.isna(r["last_date"])
            or (newest and r["last_date"] < newest)
        ):
            out.append(str(r["symbol"]))
    return out


def load_news(
    paths: dict[str, Path], symbol: Optional[str] = None, limit: int = 20
) -> pd.DataFrame:
    """Processed news signals (headline, source, sentiment), newest first.

    Without a symbol only relevant items are returned: followed companies, the PSX and the
    Pakistani economy, without routine notices. With a symbol, items that only name the
    stock (market reports) are included and have ``only_mentioned`` set.
    """
    f = paths["processed_news"] / "news_signals.parquet"
    if not f.exists():
        return pd.DataFrame()
    try:
        df = read_parquet(f)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    if symbol:

        def named_in(column: str) -> pd.Series:
            if column not in df.columns:
                return pd.Series(False, index=df.index)
            return df[column].map(
                lambda v: v is not None and not isinstance(v, (str, float)) and symbol in list(v)
            )

        about = (df["primary_symbol"] == symbol) | named_in("matched_symbols")
        listed = named_in("mentioned_symbols")
        df = df.assign(only_mentioned=~about)[about | listed]
    elif "scope" in df.columns:
        df = df[(df["scope"] != OTHER) & ~df["event_category"].isin(ROUTINE_NOTICES)]
    sort_key = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df = df.assign(_ts=sort_key).sort_values("_ts", ascending=False).drop(columns="_ts")
    if "only_mentioned" in df.columns:
        # Market reports come several times a day; keep room for the company's own news.
        extra = df["only_mentioned"] & (df["only_mentioned"].cumsum() > max(limit // 3, 1))
        df = df[~extra]
    return df.head(limit).reset_index(drop=True)


def load_macro(paths: dict[str, Path]) -> pd.DataFrame:
    """Daily macro table (USD/PKR, Brent, KSE-100, SBP rates), oldest first."""
    f = paths["processed_macro"] / "macro_daily.parquet"
    if not f.exists():
        return pd.DataFrame()
    try:
        df = read_parquet(f)
    except Exception:
        return pd.DataFrame()
    if df.empty or "session_date" not in df.columns:
        return df
    return df.sort_values("session_date").reset_index(drop=True)


def macro_move(
    paths: dict[str, Path], indicator: MacroIndicatorType
) -> Optional[tuple[str, float, float]]:
    """(day, value, change in percent) of the newest observation of a market series.

    The daily macro table repeats the last known value on sessions that are still to come,
    so the change is worked out from the observations themselves.
    """
    f = paths["raw_macro"] / "macro_raw.parquet"
    if not f.exists():
        return None
    try:
        raw = read_parquet(f)
    except Exception:
        return None
    rows = raw[raw["indicator"] == indicator.value].sort_values("observation_date")
    rows = rows.drop_duplicates("observation_date", keep="last")
    if len(rows) < 2:
        return None
    before, last = (float(v) for v in rows["value"].tail(2))
    return str(rows["observation_date"].iloc[-1])[:10], last, (last / before - 1.0) * 100.0


def sector_moves(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Average 1-day move per sector, strongest first."""
    if snapshot.empty or snapshot["chg_1d"].isna().all():
        return pd.DataFrame(columns=["sector", "chg_1d", "stocks"])
    g = (
        snapshot.dropna(subset=["chg_1d"])
        .groupby("sector")
        .agg(chg_1d=("chg_1d", "mean"), stocks=("symbol", "count"))
        .reset_index()
    )
    return g.sort_values("chg_1d", ascending=False).reset_index(drop=True)


def format_pkt(iso_ts: Any, fmt: str = "%a %d %b · %H:%M PKT") -> str:
    """Format an ISO timestamp in Pakistan time (naive timestamps are taken as UTC)."""
    try:
        ts = pd.Timestamp(iso_ts)
    except (ValueError, TypeError):
        return str(iso_ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("Asia/Karachi").strftime(fmt)


def latest_steps(
    runs: list[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """Newest full live run, with each step replaced by any later rerun of that step.

    Returns (full_run, tasks); each task gains `rerun: True` when it comes from a rerun.
    """
    live = [r for r in runs if not r.get("dry_run")]  # runs are newest first
    base_idx = next((i for i, r in enumerate(live) if not r.get("partial")), None)
    if base_idx is None:
        return (live[0], list(live[0].get("tasks", []))) if live else (None, [])
    base = live[base_idx]
    tasks = {t.get("step"): dict(t) for t in base.get("tasks", [])}
    for rerun in reversed(live[:base_idx]):  # oldest rerun first, newest wins
        for t in rerun.get("tasks", []):
            tasks[t.get("step")] = {**t, "rerun": True, "rerun_at": rerun.get("started_at")}
    order = [t.get("step") for t in base.get("tasks", [])]
    order += [s for s in tasks if s not in order]
    return base, [tasks[s] for s in order]


# ---- Chart overlays and signals (Phase 1 indicators) -----------------------------

PATTERN_COLUMNS: dict[str, tuple[str, str]] = {
    # column: (label, "bull" | "bear")
    "cdl_hammer": ("Hammer", "bull"),
    "cdl_inverted_hammer": ("Inverted hammer", "bull"),
    "cdl_hanging_man": ("Hanging man", "bear"),
    "cdl_shooting_star": ("Shooting star", "bear"),
    "bb_w_bottom": ("Bollinger W-bottom", "bull"),
}


def chart_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """Heikin-Ashi candles, Parabolic SAR and pattern flags on the prices as traded
    (the same scale as the candles on the chart), one row per session."""
    from psx_predictor.features.technical import (
        compute_awesome_oscillator,
        compute_bollinger_bands,
        compute_bollinger_squeeze,
        compute_bollinger_w_bottom,
        compute_candlestick_patterns,
        compute_heikin_ashi,
        compute_parabolic_sar,
        compute_rsi,
        compute_rsi_head_shoulders,
    )

    if prices.empty:
        return pd.DataFrame()
    df = prices.reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float).fillna(close) if "high" in df else close
    low = df["low"].astype(float).fillna(close) if "low" in df else close
    open_ = df["open"].astype(float).fillna(close) if "open" in df else close
    bands = compute_bollinger_bands(close)
    rsi = compute_rsi(close)
    out: dict[str, pd.Series] = {"trade_date": df[_date_col(df)], "close": close}
    out.update(compute_heikin_ashi(open_, high, low, close))
    out.update(compute_parabolic_sar(high, low, close))
    out.update(compute_awesome_oscillator(high, low, close))
    out.update(compute_bollinger_squeeze(bands["bb_bandwidth"]))
    out.update(compute_candlestick_patterns(open_, high, low, close))
    out["bb_w_bottom"] = compute_bollinger_w_bottom(
        low, close, bands["bb_lower"], bands["bb_middle"]
    )
    out["rsi_hs"] = compute_rsi_head_shoulders(rsi)
    out["high"], out["low"] = high, low
    return pd.DataFrame(out)


def _last_fired(ind: pd.DataFrame, col: str, value: float = 1.0) -> Optional[str]:
    hits = ind.loc[ind[col] == value, "trade_date"]
    return str(pd.Timestamp(hits.iloc[-1]).date()) if len(hits) else None


def signal_summary(ind: pd.DataFrame) -> list[dict[str, str]]:
    """Plain-language reading of each Phase 1 indicator on the latest session."""
    if ind.empty:
        return []
    last = ind.iloc[-1]
    rows: list[dict[str, str]] = []

    def tone(v: float) -> str:
        return "Bullish" if v > 0 else "Bearish" if v < 0 else "Neutral"

    streak = float(last.get("ha_streak", np.nan))
    if np.isfinite(streak):
        n = int(abs(streak))
        rows.append(
            {
                "Indicator": "Heikin-Ashi trend",
                "Reading": tone(streak),
                "Detail": f"{n} {'rising' if streak > 0 else 'falling'} candle"
                + ("s" if n != 1 else "")
                + " in a row",
            }
        )
    sar_dir = float(last.get("psar_dir", np.nan))
    if np.isfinite(sar_dir):
        rows.append(
            {
                "Indicator": "Parabolic SAR",
                "Reading": tone(sar_dir),
                "Detail": f"Stop-and-reverse level {float(last['psar']):,.2f} "
                + ("below" if sar_dir > 0 else "above")
                + " the price",
            }
        )
    ao = float(last.get("ao", np.nan))
    if np.isfinite(ao):
        saucer = _last_fired(ind, "ao_saucer", 1.0)
        rows.append(
            {
                "Indicator": "Awesome Oscillator",
                "Reading": tone(ao),
                "Detail": ("Above" if ao > 0 else "Below")
                + " zero"
                + (f"; last bullish saucer {saucer}" if saucer else ""),
            }
        )
    rank = float(last.get("bb_bw_rank_126", np.nan))
    if np.isfinite(rank):
        rows.append(
            {
                "Indicator": "Bollinger squeeze",
                "Reading": "Squeeze" if rank <= 0.1 else "No squeeze",
                "Detail": f"Bands narrower than on {1 - rank:.0%} of the last 126 sessions",
            }
        )
    for col, (label, kind) in PATTERN_COLUMNS.items():
        when = _last_fired(ind, col)
        rows.append(
            {
                "Indicator": label,
                "Reading": ("Bullish" if kind == "bull" else "Bearish")
                if when == str(pd.Timestamp(last["trade_date"]).date())
                else "Not today",
                "Detail": f"Last seen {when}" if when else "Not seen in this history",
            }
        )
    top, bottom = _last_fired(ind, "rsi_hs", -1.0), _last_fired(ind, "rsi_hs", 1.0)
    today = str(pd.Timestamp(last["trade_date"]).date())
    rows.append(
        {
            "Indicator": "RSI head-and-shoulders",
            "Reading": "Bearish" if top == today else "Bullish" if bottom == today else "Not today",
            "Detail": f"Last top {top or 'none'}; last inverse {bottom or 'none'}",
        }
    )
    return rows


def indicator_tally(ind: pd.DataFrame) -> tuple[int, int]:
    """How many of the Chart signals read Bullish and Bearish on the latest session."""
    rows = signal_summary(ind)
    up = sum(1 for r in rows if r["Reading"] == "Bullish")
    down = sum(1 for r in rows if r["Reading"] == "Bearish")
    return up, down
