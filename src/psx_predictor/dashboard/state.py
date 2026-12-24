"""Cached data loaders and the shared stock selection for the dashboard pages."""

import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd
import streamlit as st

from psx_predictor.backtesting.universe import TestUniverse, load_test_universe
from psx_predictor.config.loader import load_config
from psx_predictor.config.schema import AppConfig
from psx_predictor.dashboard import data
from psx_predictor.macro.schemas import MacroIndicatorType
from psx_predictor.news.calendar import PKT_TZ
from psx_predictor.storage.paths import get_storage_paths

if TYPE_CHECKING:
    from psx_predictor.dashboard.jobs import JobManager
    from psx_predictor.research.facts import StockFacts

CACHE_TTL_SECONDS = 300
SYMBOL_KEY = "psx_symbol"


@st.cache_resource
def get_config() -> AppConfig:
    return load_config()


def get_paths() -> dict[str, Path]:
    return get_storage_paths(get_config().settings.data_dir)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def predictions() -> pd.DataFrame:
    return data.load_predictions(get_paths())


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def prices(symbol: str) -> pd.DataFrame:
    return data.load_prices(get_paths(), symbol)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def chart_indicators(symbol: str) -> pd.DataFrame:
    """Heikin-Ashi, Parabolic SAR and pattern flags for the Stock page chart."""
    return data.chart_indicators(prices(symbol))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def smart_money(symbol: str) -> pd.DataFrame:
    """Daily accumulation/distribution footprints and score for one stock."""
    from psx_predictor.quant.smart_money import smart_money_frame

    return smart_money_frame(prices(symbol))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def smart_money_board() -> pd.DataFrame:
    """Latest smart money score for every stock in the universe, highest first."""
    from psx_predictor.quant.smart_money import latest_reading

    rows = []
    for sym in symbols():
        r = latest_reading(sym, smart_money(sym))
        if r is not None:
            rows.append(r.to_row())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def test_universe() -> TestUniverse:
    """Every past and present KMI-30 stock with the days it was in the index."""
    return load_test_universe(get_paths(), symbols(), prices)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def smart_money_test() -> dict[str, pd.DataFrame]:
    """How later returns followed each score bucket across the universe."""
    from psx_predictor.quant.smart_money import score_backtest

    universe = test_universe()
    frames = {sym: smart_money(sym) for sym in universe.prices}
    return score_backtest(
        {s: f for s, f in frames.items() if not f.empty}, membership=universe.membership
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def futures_rows() -> pd.DataFrame:
    from psx_predictor.flows.futures import FuturesStore

    return FuturesStore(get_paths()).load_rows()


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def futures_view(symbol: str) -> pd.DataFrame:
    """Daily futures share and basis for one stock (empty when it has no futures)."""
    from psx_predictor.flows.futures import positioning

    rows = futures_rows()
    return pd.DataFrame() if rows.empty else positioning(rows, symbol)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def futures_test() -> pd.DataFrame:
    from psx_predictor.flows.futures import signal_test

    frames = {s: futures_view(s) for s in symbols()}
    return signal_test({s: f for s, f in frames.items() if not f.empty})


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def insider_events(symbol: str) -> pd.DataFrame:
    """Insider filings and buy-back notices for one stock, newest first."""
    from psx_predictor.flows.insiders import insider_events as events
    from psx_predictor.flows.insiders import load_announcements

    return events(load_announcements(get_paths()), symbol)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def research_stances() -> dict[str, str]:
    """Latest valid research stance per symbol (empty when no research files)."""
    try:
        from psx_predictor.research.store import ResearchStore

        files = ResearchStore(research_dir=get_paths()["root"] / "research").scan()
    except Exception:
        return {}
    latest: dict[str, Any] = {}
    for rf in files:
        if not rf.is_valid or rf.report is None or rf.research_date is None:
            continue
        cur = latest.get(rf.symbol)
        if cur is None or cur.research_date < rf.research_date:
            latest[rf.symbol] = rf
    return {sym: str(rf.report.recommendation.stance or "—").title() for sym, rf in latest.items()}


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def stock_facts() -> "dict[str, StockFacts]":
    """Official numbers and the fair value of every followed stock."""
    from psx_predictor.research.facts import load_facts

    return load_facts(get_paths(), today())


def stock_ranking() -> pd.DataFrame:
    """Rank, scores and rating of every followed stock today, best first."""
    from psx_predictor.research.ranking import rate

    return rate(stock_facts().values())


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def rating_track() -> pd.DataFrame:
    """Every rating so far with its lead over the KSE-100."""
    from psx_predictor.research.store import ResearchStore
    from psx_predictor.research.track import load_track

    paths = get_paths()
    return load_track(paths, ResearchStore(research_dir=paths["root"] / "research").scan())


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def snapshot() -> pd.DataFrame:
    return data.universe_snapshot(get_config(), get_paths(), predictions(), research_stances())


@st.cache_data(ttl=60, show_spinner=False)
def pipeline_runs(limit: int = 20) -> list[dict[str, Any]]:
    return data.read_pipeline_runs(get_paths()["root"] / "pipeline.log", limit=limit)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def news(symbol: Optional[str] = None, limit: int = 20) -> pd.DataFrame:
    return data.load_news(get_paths(), symbol=symbol, limit=limit)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def macro() -> pd.DataFrame:
    return data.load_macro(get_paths())


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def macro_move(indicator: str) -> Optional[tuple[str, float, float]]:
    """(day, value, change in percent) of the newest KSE_100 or USD_PKR observation."""
    return data.macro_move(get_paths(), MacroIndicatorType(indicator))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def adjusted_closes(symbol: str) -> pd.Series:
    """Adjusted closes (splits, bonus issues and dividends) for the quant studies."""
    from psx_predictor.quant.risk import adjusted_closes as _adjusted

    df = prices(symbol)
    if df.empty:
        return pd.Series(dtype=float)
    if "symbol" not in df.columns:
        df = df.assign(symbol=symbol)
    return _adjusted(df)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def risk_view(symbol: str, horizon: int = 21) -> dict[str, Any]:
    """Monte Carlo cone, volatility regime and expected move around results."""
    from psx_predictor.quant.events import expected_move, results_dates
    from psx_predictor.quant.risk import monte_carlo_cone, realised_vol

    closes = adjusted_closes(symbol)
    out: dict[str, Any] = {"closes": closes}
    if len(closes) < 60:
        return out
    try:
        out["cone"] = monte_carlo_cone(closes, horizon=horizon, n_paths=4000)
    except ValueError:
        pass
    out["vol"] = realised_vol(closes)
    all_news = data.load_news(get_paths(), symbol=symbol, limit=100_000)
    out["move"] = expected_move(closes, results_dates(all_news, symbol))
    return out


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def universe_closes() -> dict[str, pd.Series]:
    return {s: c for s in symbols() if not (c := adjusted_closes(s)).empty}


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def pairs_scan(lookback: int = 504) -> pd.DataFrame:
    from psx_predictor.quant.pairs import scan_pairs

    sectors = {s.symbol: s.sector for s in get_config().stocks}
    return scan_pairs(universe_closes(), lookback=lookback, sectors=sectors)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def oil_study(syms: tuple[str, ...]) -> dict[str, Any]:
    from psx_predictor.quant.oil_money import (
        oil_money_backtest,
        oil_money_study,
        seeded_indicators,
    )

    closes = {s: c for s in syms if not (c := adjusted_closes(s)).empty}
    m = macro()
    study: dict[str, Any] = dict(oil_money_study(closes, m))
    runs = {}
    for s, c in closes.items():
        try:
            runs[s] = oil_money_backtest(c, m, s)
        except ValueError:
            continue
    study["runs"] = runs
    study["seeded"] = seeded_indicators(get_paths()["raw_macro"] / "macro_raw.parquet")
    return study


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def portfolio_view(cap: float = 0.15, lookback: int = 252, rebalance: int = 21) -> dict[str, Any]:
    """Today's weights per scheme, the correlation network and the rebalancing backtest."""
    from psx_predictor.quant.portfolio import (
        compare_portfolios,
        correlation_network,
        current_weights,
    )

    closes = universe_closes()
    out: dict[str, Any] = {}
    try:
        out["weights"], out["stats"] = current_weights(closes, lookback=lookback, cap=cap)
        out["network"] = correlation_network(closes, lookback=lookback)
        table, runs = compare_portfolios(closes, lookback=lookback, rebalance=rebalance, cap=cap)
        out["table"] = table
        out["equity"] = pd.DataFrame({r.method: r.equity for r in runs.values()})
    except ValueError as e:
        out["error"] = str(e)
    return out


def tradable_symbols() -> list[str]:
    """Followed stocks and every other stock with a saved price file."""
    folder = get_paths()["processed_prices"]
    return sorted({*symbols(), *(f.stem for f in folder.glob("*.parquet"))})


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def ten_day_outlook() -> pd.DataFrame:
    """The newest ten-day ranking of all followed stocks."""
    from psx_predictor.predictions.shared_live import latest_outlook, load_outlook

    return latest_outlook(load_outlook(get_paths()))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def paper_results() -> dict[str, pd.DataFrame]:
    """Values, trades, positions, notes and the summary of the paper accounts."""
    from psx_predictor.macro.schemas import MacroIndicatorType
    from psx_predictor.macro.storage import MacroStorage
    from psx_predictor.paper.accounts import load_replay, summarize
    from psx_predictor.paper.decisions import load_decisions

    result = load_replay(get_paths())
    index = MacroStorage(storage_paths=get_paths()).index_closes(MacroIndicatorType.KMI_30)
    return {
        "values": result.values,
        "trades": result.trades,
        "positions": result.positions,
        "summary": summarize(result),
        "notes": load_decisions(get_paths()),
        "index": pd.DataFrame({"session": [d.isoformat() for d in index.index], "kmi30": index}),
    }


def own_symbols() -> list[str]:
    """Stocks entered on the My portfolio page."""
    from psx_predictor.portfolio.holdings import held_symbols

    return held_symbols(get_paths())


def today() -> datetime.date:
    """The date in Pakistan."""
    return datetime.datetime.now(PKT_TZ).date()


def _followed_and_owned() -> list[str]:
    return sorted({*symbols(), *own_symbols()})


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def company_notices() -> pd.DataFrame:
    from psx_predictor.companies.notices import load_notices

    return load_notices(get_paths())


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def company_figures(symbol: str) -> pd.DataFrame:
    """Sales, profit and EPS of one stock, newest first, beside the year before."""
    from psx_predictor.companies.figures import compared, load_figures

    return compared(load_figures(get_paths()), symbol)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def company_results() -> pd.DataFrame:
    """The newest result of every followed and owned stock, best change first."""
    from psx_predictor.companies.figures import load_figures
    from psx_predictor.companies.group import load_group
    from psx_predictor.companies.results import results_table

    figures = load_figures(get_paths())
    group = load_group(get_paths(), figures)
    return results_table(figures, company_notices(), today(), _followed_and_owned(), group)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def coming_events() -> pd.DataFrame:
    """Payouts and meetings of followed and owned stocks in the next 60 days."""
    from psx_predictor.companies.events import coming_up

    return coming_up(get_paths(), _followed_and_owned(), today(), company_notices())


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def past_payouts() -> pd.DataFrame:
    """Payouts of followed and owned stocks that have gone ex, newest first."""
    from psx_predictor.companies.events import past_payouts as past

    closes = {}
    for sym in _followed_and_owned():
        frame = prices(sym)
        if not frame.empty:
            days = pd.to_datetime(frame["trade_date"]).dt.strftime("%Y-%m-%d")
            closes[sym] = pd.Series(frame["close"].to_numpy(dtype=float), index=days)
    return past(get_paths(), _followed_and_owned(), today(), closes)


@st.cache_resource(show_spinner=False)
def _last_run_seen() -> dict[str, float]:
    return {}


def refresh_after_run() -> None:
    """Read the files again once a daily run has finished, instead of after five minutes."""
    log = get_paths()["root"] / "pipeline.log"
    finished = log.stat().st_mtime if log.exists() else 0.0
    seen = _last_run_seen()
    if seen.setdefault("at", finished) != finished:
        seen["at"] = finished
        refresh()


def refresh() -> None:
    """Drop cached data so the next render reads files from disk again."""
    st.cache_data.clear()


def symbols() -> list[str]:
    return [s.symbol for s in get_config().stocks]


def selected_symbol() -> str:
    """Stock chosen anywhere in the app (header search, watchlist row, stock page)."""
    syms = symbols()
    cur = st.session_state.get(SYMBOL_KEY)
    if cur not in syms:
        cur = syms[0] if syms else ""
        st.session_state[SYMBOL_KEY] = cur
    return str(cur)


def select_symbol(symbol: str) -> None:
    st.session_state[SYMBOL_KEY] = symbol


@st.cache_resource
def job_manager() -> "JobManager":
    """One job manager per dashboard process, writing to data/jobs/."""
    from psx_predictor.dashboard.jobs import JobManager

    return JobManager(jobs_dir=get_paths()["root"] / "jobs", cwd=Path.cwd())


def commands_allowed() -> bool:
    """Run buttons only work for someone using the dashboard on this computer."""
    from psx_predictor.dashboard.jobs import is_local_request

    try:
        ip = st.context.ip_address
    except Exception:
        ip = None
    return is_local_request(st.get_option("server.address"), ip)
