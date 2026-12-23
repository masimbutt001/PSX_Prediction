"""The stocks a universe-wide test should look at, and on which days.

Testing today's KMI-30 over past years only looks at the companies that made it into
today's list, which flatters every result. With the saved KMI-30 lists (`psx data kmi30`)
a test covers every stock that was in the index, only on the days it was in it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from psx_predictor.collectors.kmi30_members import KMI30Members

# For each session of one stock, whether the stock was in the index.
Membership = Callable[[Iterable[Any]], np.ndarray]

# A stock that was in the index for fewer sessions than this says nothing about a rule.
MIN_MEMBER_SESSIONS = 60


@dataclass
class TestUniverse:
    """Prices to test on, each with the days on which the stock was in KMI-30."""

    __test__ = False  # not a pytest class

    prices: dict[str, pd.DataFrame]
    membership: dict[str, Membership] = field(default_factory=dict)
    without_prices: list[str] = field(default_factory=list)

    @property
    def point_in_time(self) -> bool:
        """True when past index lists are used, False when only today's list is known."""
        return bool(self.membership)

    @property
    def note(self) -> str:
        """One sentence on which stocks and days the test covers."""
        if not self.point_in_time:
            return (
                "Tested on today's KMI-30 stocks only, which flatters past results. "
                "Run 'psx data kmi30' to load the past lists."
            )
        text = (
            f"Tested on the {len(self.prices)} stocks that were in KMI-30 at some time, "
            "each only while it was in the index."
        )
        if self.without_prices:
            text += f" No prices for {', '.join(self.without_prices)}."
        return text


def load_test_universe(
    storage_paths: dict[str, Path],
    symbols: Iterable[str],
    read_prices: Callable[[str], pd.DataFrame],
) -> TestUniverse:
    """Prices and index days of every past and present KMI-30 stock.

    Without saved lists the universe is ``symbols`` (today's stocks) on all days.
    """
    members = KMI30Members(storage_paths)
    past = members.ever_members()
    prices: dict[str, pd.DataFrame] = {}
    if not past:
        for sym in symbols:
            df = read_prices(sym)
            if not df.empty:
                prices[sym] = df
        return TestUniverse(prices)

    membership: dict[str, Membership] = {}
    missing: list[str] = []
    for sym in past:
        df = read_prices(sym)
        if df.empty or "trade_date" not in df.columns:
            missing.append(sym)
            continue
        mask = members.member_mask(sym, df["trade_date"])
        if mask is None or int(mask.sum()) < MIN_MEMBER_SESSIONS:
            continue
        prices[sym] = df
        membership[sym] = _membership(members, sym)
    return TestUniverse(prices, membership, missing)


def _membership(members: KMI30Members, symbol: str) -> Membership:
    def in_index(days: Iterable[Any]) -> np.ndarray:
        mask: Optional[np.ndarray] = members.member_mask(symbol, days)
        assert mask is not None
        return mask

    return in_index
