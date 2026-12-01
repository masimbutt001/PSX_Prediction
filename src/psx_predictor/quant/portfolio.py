"""KMI-30 portfolio builder: correlation network and long-only weighting schemes.

Weights are always long only and sum to one, with a cap per stock. Covariance is
estimated on the trailing `lookback` sessions with Ledoit-Wolf shrinkage, which keeps
30-stock estimates from a year of data stable enough to optimise on.

The backtest rebalances every `rebalance` sessions using only the data before that
session, lets weights drift between rebalances, and pays PSX's one-way cost on the
turnover.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from psx_predictor.backtesting.periods import split_summary
from psx_predictor.backtesting.simulator import TransactionCostModel

TRADING_DAYS = 252
METHODS: dict[str, str] = {
    "equal": "Equal weight",
    "inverse_vol": "Inverse volatility",
    "min_variance": "Minimum variance",
    "risk_parity": "Risk parity",
    "max_diversification": "Maximum diversification",
}


def returns_matrix(closes: dict[str, pd.Series]) -> pd.DataFrame:
    """Daily simple returns, one column per stock, on the union of session dates (NaN
    where a stock had not listed yet or did not trade)."""
    frame = pd.DataFrame({s: c for s, c in closes.items() if c is not None and len(c) > 1})
    return frame.sort_index().pct_change(fill_method=None).iloc[1:]


def shrunk_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf covariance of daily returns (rows with any gap dropped)."""
    from sklearn.covariance import LedoitWolf

    clean = returns.dropna()
    if len(clean) < 30:
        raise ValueError("Need at least 30 common sessions to estimate covariance.")
    cov = LedoitWolf().fit(clean.to_numpy()).covariance_
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def _project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """Closest point to v with 0 <= w <= cap and sum(w) = 1 (bisection on the shift)."""
    lo, hi = float(v.min() - 1.0), float(v.max())
    for _ in range(100):
        mid = (lo + hi) / 2
        if np.clip(v - mid, 0.0, cap).sum() > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - (lo + hi) / 2, 0.0, cap)
    return w / w.sum()


def _solve(
    objective: Callable[[np.ndarray], float],
    n: int,
    cap: float,
    x0: Optional[np.ndarray] = None,
) -> np.ndarray:
    from scipy.optimize import minimize

    start = x0 if x0 is not None else np.full(n, 1.0 / n)
    res = minimize(
        objective,
        start,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = np.clip(res.x if res.success else start, 0.0, cap)
    return _project_capped_simplex(w, cap)


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance from each stock (sums to one)."""
    w = np.asarray(weights, dtype=float)
    c = np.asarray(cov, dtype=float)
    total = float(w @ c @ w)
    if total <= 0:
        return np.full(len(w), 1.0 / len(w))
    return w * (c @ w) / total


def compute_weights(cov: pd.DataFrame, method: str, cap: float = 0.15) -> pd.Series:
    """Long-only weights for one scheme. `cap` is the most any one stock may hold
    (raised to 1/n when there are too few stocks for it to be feasible)."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(METHODS)}.")
    c = cov.to_numpy(dtype=float)
    n = len(c)
    cap = max(cap, 1.0 / n + 1e-9)
    vol = np.sqrt(np.diag(c))
    if method == "equal":
        w = np.full(n, 1.0 / n)
    elif method == "inverse_vol":
        w = _project_capped_simplex((1.0 / vol) / (1.0 / vol).sum(), cap)
    elif method == "min_variance":
        w = _solve(lambda x: float(x @ c @ x) * 1e4, n, cap)
    elif method == "risk_parity":
        # Equal risk contribution: minimise the spread of each stock's risk share.
        target = 1.0 / n

        def erc(x: np.ndarray) -> float:
            rc = risk_contributions(x, c)
            return float(((rc - target) ** 2).sum()) * 1e4

        x0 = _project_capped_simplex((1.0 / vol) / (1.0 / vol).sum(), cap)
        w = _solve(erc, n, cap, x0=x0)
    else:  # max_diversification: weighted average volatility / portfolio volatility
        w = _solve(lambda x: -float(x @ vol) / float(np.sqrt(x @ c @ x)), n, cap)
    return pd.Series(w, index=cov.index, name=method)


def portfolio_stats(weights: pd.Series, cov: pd.DataFrame) -> dict[str, float]:
    """Annualised volatility, diversification ratio and effective number of stocks."""
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    c = cov.to_numpy()
    var = float(w @ c @ w)
    vol = np.sqrt(np.diag(c))
    return {
        "volatility": float(np.sqrt(var * TRADING_DAYS)),
        "diversification": float(w @ vol / np.sqrt(var)) if var > 0 else float("nan"),
        "effective_stocks": float(1.0 / (w**2).sum()) if (w**2).sum() > 0 else 0.0,
        "largest_weight": float(w.max()),
    }


# --------------------------------------------------------------------------- network


def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """sqrt(2(1 - rho)): 0 for stocks that move identically, 2 for exact opposites."""
    return np.sqrt((2.0 * (1.0 - corr.clip(-1.0, 1.0))).clip(lower=0.0))


def minimum_spanning_tree(corr: pd.DataFrame) -> pd.DataFrame:
    """Edges of the tree that joins every stock using the strongest correlations.
    Columns: a, b, corr. Stocks with the most edges sit at the centre of the market."""
    from scipy.sparse.csgraph import minimum_spanning_tree as mst

    d = correlation_distance(corr).to_numpy().copy()
    # A zero distance means "no edge" to scipy, so nudge identical pairs apart.
    d = np.where(d <= 0, 1e-9, d)
    np.fill_diagonal(d, 0.0)
    tree = mst(d).tocoo()
    names = list(corr.index)
    rows = [
        {"a": names[i], "b": names[j], "corr": float(corr.iloc[i, j])}
        for i, j in zip(tree.row, tree.col, strict=True)
    ]
    return pd.DataFrame(rows, columns=["a", "b", "corr"])


def clusters(corr: pd.DataFrame, n_clusters: int = 5) -> pd.Series:
    """Groups of stocks that move together (average-linkage on correlation distance)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    if len(corr) < 2:
        return pd.Series(1, index=corr.index, name="cluster")
    d = correlation_distance(corr).to_numpy().copy()
    np.fill_diagonal(d, 0.0)
    z = linkage(squareform(d, checks=False), method="average")
    labels = fcluster(z, t=min(n_clusters, len(corr)), criterion="maxclust")
    return pd.Series(labels, index=corr.index, name="cluster")


def network_layout(corr: pd.DataFrame) -> pd.DataFrame:
    """2-D positions where nearby stocks move together (classical MDS on distance)."""
    d = correlation_distance(corr).to_numpy() ** 2
    n = len(d)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ d @ j
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(vals)[::-1][:2]
    pos = vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))
    return pd.DataFrame(pos, index=corr.index, columns=["x", "y"])


def correlation_network(
    closes: dict[str, pd.Series], lookback: int = TRADING_DAYS, n_clusters: int = 5
) -> dict[str, Any]:
    """Correlation matrix, tree edges, clusters, layout and per-stock centrality over
    the last `lookback` sessions."""
    rets = returns_matrix(closes).tail(lookback)
    rets = rets.loc[:, rets.notna().mean() >= 0.8]
    corr = rets.corr(min_periods=60).dropna(how="all").dropna(axis=1, how="all")
    corr = corr.loc[corr.index, corr.index]
    if len(corr) < 3:
        raise ValueError("Need at least three stocks with a year of prices.")
    edges = minimum_spanning_tree(corr)
    degree = pd.concat([edges["a"], edges["b"]]).value_counts()
    nodes = network_layout(corr)
    nodes["cluster"] = clusters(corr, n_clusters)
    nodes["degree"] = degree.reindex(nodes.index).fillna(0).astype(int)
    off = corr.where(~np.eye(len(corr), dtype=bool))
    nodes["avg_corr"] = off.mean(axis=1)
    return {
        "corr": corr,
        "edges": edges,
        "nodes": nodes,
        "avg_corr": float(np.nanmean(off.to_numpy())),
    }


# --------------------------------------------------------------------------- backtest


@dataclass
class PortfolioRun:
    """Result of rebalancing one scheme through history."""

    method: str
    equity: pd.Series  # growth of 1, by session
    weights: pd.DataFrame  # target weights at each rebalance
    turnover: float  # average one-way turnover per rebalance
    periods: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        eq = self.equity
        rets = eq.pct_change().dropna()
        years = len(rets) / TRADING_DAYS
        total = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) else 0.0
        vol = float(rets.std() * np.sqrt(TRADING_DAYS)) if len(rets) > 1 else float("nan")
        cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
        return {
            "method": self.method,
            "name": METHODS.get(self.method, self.method),
            "sessions": len(eq),
            "rebalances": len(self.weights),
            "total_return": total,
            "cagr": float(cagr),
            "volatility": vol,
            "return_to_risk": float(cagr / vol) if vol and vol > 0 else float("nan"),
            "max_drawdown": float((eq / eq.cummax() - 1).min()),
            "avg_turnover": self.turnover,
            **{k: v for k, v in self.periods.items() if k != "split_date"},
            "split_date": self.periods.get("split_date"),
        }


def backtest_portfolio(
    closes: dict[str, pd.Series],
    method: str,
    lookback: int = TRADING_DAYS,
    rebalance: int = 21,
    cap: float = 0.15,
    min_history: float = 0.9,
    split_date: Optional[dt.date] = None,
    benchmark_equity: Optional[pd.Series] = None,
) -> PortfolioRun:
    """Rebalance every `rebalance` sessions to `method` weights estimated on the
    previous `lookback` sessions. A stock joins once it has `min_history` of that window.
    The benchmark for the early/later split defaults to this run itself unless
    `benchmark_equity` (growth of 1 on the same sessions) is given."""
    rets = returns_matrix(closes)
    if len(rets) <= lookback + rebalance:
        raise ValueError(
            f"Need more than {lookback + rebalance} sessions of prices (have {len(rets)})."
        )
    cost = TransactionCostModel().total_one_way_pct
    values = rets.fillna(0.0).to_numpy()
    cols = list(rets.columns)
    held = np.zeros(len(cols))  # current weights (fraction of portfolio)
    equity = [1.0]
    dates = [rets.index[lookback - 1]]
    targets: list[pd.Series] = []
    turnovers: list[float] = []
    for i in range(lookback, len(rets)):
        if (i - lookback) % rebalance == 0:
            window = rets.iloc[i - lookback : i]
            ok = window.columns[window.notna().mean() >= min_history]
            if len(ok) >= 2:
                cov = shrunk_covariance(window[ok].fillna(0.0))
                w = compute_weights(cov, method, cap)
                target = np.zeros(len(cols))
                target[[cols.index(c) for c in ok]] = w.to_numpy()
                turn = float(np.abs(target - held).sum())
                # Buying from cash costs one side; switching costs both sides.
                equity[-1] *= 1.0 - cost * turn
                turnovers.append(turn / 2 if held.sum() > 0 else turn)
                held = target
                targets.append(pd.Series(target, index=cols, name=rets.index[i]))
        day = values[i]
        growth = float(held @ (1.0 + day))
        equity.append(equity[-1] * growth if held.sum() > 0 else equity[-1])
        if growth > 0:
            held = held * (1.0 + day) / growth
        dates.append(rets.index[i])
    eq = pd.Series(equity, index=pd.Index(dates, name="trade_date"), name=method)
    days = [pd.Timestamp(d).date() for d in eq.index]
    curve = pd.DataFrame({"trade_date": days, "total_equity": eq.to_numpy()})
    bench = benchmark_equity.reindex(eq.index).ffill() if benchmark_equity is not None else eq
    bench_curve = pd.DataFrame({"trade_date": days, "total_equity": bench.to_numpy()})
    periods = split_summary(curve, bench_curve, 1.0, split_date=split_date)
    weights = pd.DataFrame(targets)
    return PortfolioRun(
        method,
        eq,
        weights,
        float(np.mean(turnovers[1:])) if len(turnovers) > 1 else 0.0,
        periods,
    )


def compare_portfolios(
    closes: dict[str, pd.Series],
    methods: Optional[list[str]] = None,
    lookback: int = TRADING_DAYS,
    rebalance: int = 21,
    cap: float = 0.15,
    split_date: Optional[dt.date] = None,
) -> tuple[pd.DataFrame, dict[str, PortfolioRun]]:
    """Every scheme on the same sessions; the early/later split compares each with
    equal weight. Returns (summary table, runs by method)."""
    keys = methods or list(METHODS)
    base = backtest_portfolio(closes, "equal", lookback, rebalance, cap, split_date=split_date)
    runs = {"equal": base}
    for m in keys:
        if m == "equal":
            continue
        runs[m] = backtest_portfolio(
            closes, m, lookback, rebalance, cap, split_date=split_date, benchmark_equity=base.equity
        )
    table = pd.DataFrame([runs[m].summary() for m in [k for k in keys if k in runs]])
    return table, runs


def current_weights(
    closes: dict[str, pd.Series],
    lookback: int = TRADING_DAYS,
    cap: float = 0.15,
    min_history: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Today's weights and risk shares for every scheme, from the last `lookback`
    sessions. Returns (weights table: stock x method, stats table: one row per method)."""
    window = returns_matrix(closes).tail(lookback)
    ok = window.columns[window.notna().mean() >= min_history]
    cov = shrunk_covariance(window[ok].fillna(0.0))
    weights = pd.DataFrame({m: compute_weights(cov, m, cap) for m in METHODS})
    stats = []
    for m in METHODS:
        s = portfolio_stats(weights[m], cov)
        rc = risk_contributions(weights[m].to_numpy(), cov.to_numpy())
        stats.append({"method": m, "name": METHODS[m], **s, "largest_risk_share": float(rc.max())})
        weights[f"{m}_risk"] = rc
    return weights, pd.DataFrame(stats)
