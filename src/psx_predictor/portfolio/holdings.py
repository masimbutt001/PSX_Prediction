"""The shares the user owns, saved in a small file on this computer only.

`data/portfolio/holdings.csv` has one row per purchase (or one per stock with the average
price). Git ignores the folder, and nothing sends it anywhere.
"""

from __future__ import annotations

import datetime as dt
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

COLUMNS = ["symbol", "shares", "buy_price", "buy_date", "saved_on"]
FILENAME = "holdings.csv"

# From these shares of the portfolio the page points out that much depends on one thing.
LARGE_STOCK = 0.25
LARGE_SECTOR = 0.40
RISK_SESSIONS = 252  # one year of daily moves
MIN_RISK_SESSIONS = 60


def holdings_file(storage_paths: dict[str, Path]) -> Path:
    """Where the user's shares are saved."""
    return storage_paths["root"] / "portfolio" / FILENAME


def load_holdings(storage_paths: dict[str, Path]) -> pd.DataFrame:
    """Saved purchases; empty when nothing was entered yet."""
    f = holdings_file(storage_paths)
    if not f.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(f, dtype={"symbol": str, "buy_date": str, "saved_on": str})
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None
    df["buy_date"] = df["buy_date"].where(df["buy_date"].notna(), None)
    return df[COLUMNS]


def clean_holdings(
    entered: pd.DataFrame,
    known: set[str],
    today: Optional[dt.date] = None,
    before: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Valid rows of an edited table, and a message for every row that cannot be used.

    A row that did not change keeps the day it was saved, so a later bonus issue can still
    be compared with it.
    """
    now = today or dt.date.today()
    old = {_key(r): r["saved_on"] for _, r in before.iterrows()} if before is not None else {}
    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    for n, (_, raw) in enumerate(entered.iterrows(), 1):
        entered_symbol = raw.get("symbol")
        symbol = "" if pd.isna(entered_symbol) else str(entered_symbol).strip().upper()
        shares, price = _number(raw.get("shares")), _number(raw.get("buy_price"))
        if not symbol and shares is None and price is None:
            continue
        name = symbol or f"Row {n}"
        if symbol not in known:
            problems.append(f"{name}: choose a stock from the list.")
            continue
        if shares is None or shares <= 0 or shares != int(shares):
            problems.append(f"{name}: enter the number of shares as a whole number above 0.")
            continue
        if price is None or price <= 0:
            problems.append(f"{name}: enter the price you paid per share.")
            continue
        day = pd.to_datetime(raw.get("buy_date"), errors="coerce")
        bought = None if pd.isna(day) else day.date()
        if bought is not None and bought > now:
            problems.append(f"{name}: the purchase date is in the future.")
            continue
        row = {
            "symbol": symbol,
            "shares": int(shares),
            "buy_price": round(price, 4),
            "buy_date": bought.isoformat() if bought else None,
        }
        rows.append({**row, "saved_on": old.get(_key(row)) or now.isoformat()})
    return pd.DataFrame(rows, columns=COLUMNS), problems


def _number(value: Any) -> Optional[float]:
    number = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(number) else float(number)


def _key(row: Any) -> tuple[Any, ...]:
    day = row["buy_date"]
    return (
        str(row["symbol"]),
        int(row["shares"]),
        round(float(row["buy_price"]), 4),
        None if day is None or pd.isna(day) else str(day)[:10],
    )


def save_holdings(storage_paths: dict[str, Path], holdings: pd.DataFrame) -> Path:
    """Save the purchases; the version before is kept as holdings_previous.csv."""
    f = holdings_file(storage_paths)
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        shutil.copy2(f, f.with_name("holdings_previous.csv"))
    tmp = f.with_suffix(".csv.tmp")
    holdings[COLUMNS].to_csv(tmp, index=False)
    tmp.replace(f)
    return f


def held_symbols(storage_paths: dict[str, Path]) -> list[str]:
    """Stocks the user owns; empty when the file is missing or cannot be read."""
    try:
        return sorted(set(load_holdings(storage_paths)["symbol"].dropna().astype(str)))
    except (OSError, ValueError):
        return []


@dataclass
class Portfolio:
    """Today's view of the user's shares."""

    positions: pd.DataFrame  # one row per stock
    as_of: Optional[str] = None
    notes: list[str] = field(default_factory=list)
    without_price: list[str] = field(default_factory=list)

    def total(self, column: str) -> float:
        """Sum of a PKR column over all stocks."""
        return float(self.positions[column].sum()) if len(self.positions) else 0.0

    @property
    def weights(self) -> dict[str, float]:
        """Each stock's part of the portfolio's value."""
        value = self.total("value")
        if value <= 0:
            return {}
        return {str(r["symbol"]): float(r["value"]) / value for _, r in self.positions.iterrows()}


def value_holdings(
    holdings: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    sectors: Optional[dict[str, str]] = None,
    listed: Optional[set[str]] = None,
) -> Portfolio:
    """Value, profit and dividends per stock from the last closing prices.

    ``prices`` are the stored daily bars, ``listed`` the stocks in the KMI-30 today.
    Dividends count from the purchase date and only for rows that have one.
    """
    from psx_predictor.processing.corporate_actions import apply_corporate_actions

    lots: list[dict[str, Any]] = []
    notes: list[str] = []
    missing: list[str] = []
    for symbol, rows in holdings.groupby("symbol", sort=True):
        raw = prices.get(str(symbol))
        if raw is None or raw.empty:
            missing.append(str(symbol))
            continue
        df = raw.copy()
        df["trade_date"] = df["trade_date"].astype(str).str[:10]
        df = df.sort_values("trade_date").reset_index(drop=True)
        if "symbol" not in df.columns:
            df["symbol"] = str(symbol)
        df, _ = apply_corporate_actions(df)
        lots.append(_position(str(symbol), rows, df, notes))
    positions = pd.DataFrame(lots)
    if positions.empty:
        return Portfolio(positions, notes=notes, without_price=missing)
    as_of = str(positions["price_day"].max())
    positions["sector"] = positions["symbol"].map(sectors or {})
    portfolio = Portfolio(positions, as_of, notes, missing)
    notes.extend(_checks(portfolio, listed))
    return portfolio


def _position(
    symbol: str, rows: pd.DataFrame, df: pd.DataFrame, notes: list[str]
) -> dict[str, Any]:
    days = df["trade_date"].astype(str)
    close = df["close"].astype(float).to_numpy()
    split = df.get("split_ratio", pd.Series(1.0, index=df.index)).fillna(1.0).to_numpy(dtype=float)
    paid_out = df.get("dividend_amount", pd.Series(0.0, index=df.index)).fillna(0.0)
    payouts = paid_out.to_numpy(dtype=float)
    # Shares owned today per share owned before each day: later bonus issues and splits.
    later = np.cumprod(split[::-1])[::-1]
    shares = int(rows["shares"].sum())
    cost = float((rows["shares"].astype(float) * rows["buy_price"].astype(float)).sum())
    dividends = 0.0
    for _, lot in rows.iterrows():
        bought = lot["buy_date"]
        if bought is not None and not pd.isna(bought):
            after = (days > str(bought)[:10]).to_numpy()
            dividends += float(lot["shares"]) * float((payouts / later)[after].sum())
        saved = lot["saved_on"]
        if saved is not None and not pd.isna(saved):
            for i in np.flatnonzero((days > str(saved)[:10]).to_numpy() & (abs(split - 1) > 1e-4)):
                notes.append(
                    f"{symbol}: 1 share became {split[i]:g} on {_day(days.iloc[i])}. If your "
                    "shares were entered before that, change the number of shares and the price."
                )
    previous = close[-2] / split[-1] if len(close) > 1 else close[-1]
    value = shares * close[-1]
    return {
        "symbol": symbol,
        "shares": shares,
        "avg_price": cost / shares,
        "price": float(close[-1]),
        "price_day": str(days.iloc[-1]),
        "value": value,
        "cost": cost,
        "day_change": shares * float(close[-1] - previous),
        "profit": value - cost,
        "dividends": dividends,
    }


def _checks(portfolio: Portfolio, listed: Optional[set[str]]) -> list[str]:
    out: list[str] = []
    table = portfolio.positions
    for symbol, share in sorted(portfolio.weights.items(), key=lambda x: -x[1]):
        if share >= LARGE_STOCK and len(table) > 1:
            out.append(f"{symbol} is {share:.0%} of your money. One bad result there hurts a lot.")
    total = portfolio.total("value")
    if total > 0 and table["sector"].notna().any():
        by_sector = table.groupby("sector")["value"].sum() / total
        for sector, share in by_sector.sort_values(ascending=False).items():
            if share >= LARGE_SECTOR and int((table["sector"] == sector).sum()) > 1:
                out.append(f"{share:.0%} of your money is in one sector: {sector}.")
    if listed:
        for symbol in table["symbol"]:
            if symbol not in listed:
                out.append(
                    f"{symbol} is not in the KMI-30 list now, so it gets no forecast here. Check "
                    "yourself whether it is still Shariah-compliant."
                )
    for _, row in table.iterrows():
        if row["price_day"] != portfolio.as_of:
            out.append(f"{row['symbol']}: the last price is from {_day(row['price_day'])}.")
    return out


def _day(text: str) -> str:
    return f"{pd.Timestamp(text):%d %b %Y}"


@dataclass
class PortfolioRisk:
    """How much the whole portfolio may move, from the last year of daily moves."""

    bad_month: float  # loss reached or passed in about 1 month out of 20
    bad_day: float  # loss reached or passed on about 1 day out of 20
    sessions: int
    shares_of_risk: dict[str, float]


def portfolio_risk(
    weights: dict[str, float], closes: dict[str, pd.Series]
) -> Optional[PortfolioRisk]:
    """Risk of today's mix of shares; None when there is too little price history.

    ``closes`` are closing prices adjusted for bonus shares and dividends.
    """
    from psx_predictor.quant.portfolio import returns_matrix, risk_contributions
    from psx_predictor.quant.risk import monte_carlo_cone

    known = {s: c for s, c in closes.items() if s in weights and len(c) > MIN_RISK_SESSIONS}
    if not known:
        return None
    moves = returns_matrix(known).tail(RISK_SESSIONS).dropna()
    if len(moves) < MIN_RISK_SESSIONS:
        return None
    w = np.array([weights[s] for s in moves.columns], dtype=float)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    daily = pd.Series(moves.to_numpy() @ w, index=moves.index)
    cone = monte_carlo_cone((1.0 + daily).cumprod(), horizon=21, n_paths=5000)
    parts = risk_contributions(w, moves.cov().to_numpy())
    return PortfolioRisk(
        bad_month=cone.var[0.95],
        bad_day=float(max(-daily.quantile(0.05), 0.0)),
        sessions=len(moves),
        shares_of_risk={str(s): float(v) for s, v in zip(moves.columns, parts, strict=True)},
    )
