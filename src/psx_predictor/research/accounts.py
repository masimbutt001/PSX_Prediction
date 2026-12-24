"""Balance sheets and cash flows, from the research files or from short extra files.

`data/research/accounts/<SYMBOL>.json` holds only these two parts for a company whose
research file was written before they were asked for. Whichever is newer counts.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

from loguru import logger
from pydantic import Field, ValidationError

from psx_predictor.research.schemas import (
    BalanceSheet,
    CashFlow,
    ResearchReport,
    Source,
    _Section,
)

FOLDER = "accounts"


class AccountsFile(_Section):
    """One extra file with the balance sheet and the cash of the last years."""

    symbol: str
    checked_on: dt.date
    balance_sheet: BalanceSheet = Field(default_factory=BalanceSheet)
    cash_flow: list[CashFlow] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


class Accounts(NamedTuple):
    """What is known about the money of a company."""

    balance: Optional[BalanceSheet]
    cash: list[CashFlow]  # newest year first
    gaps: list[str]

    @property
    def debt_to_assets(self) -> Optional[float]:
        """All borrowing, Islamic financing included, in percent of the assets."""
        b = self.balance
        if b is None or not b.total_assets_pkr_bn:
            return None
        parts = (b.interest_bearing_debt_pkr_bn, b.islamic_financing_pkr_bn)
        known = [x for x in parts if x is not None]
        # With only one of the two on file the sum would look better than it is.
        if not known or (len(known) == 1 and b.debt_split_known):
            return None
        return sum(known) / b.total_assets_pkr_bn * 100

    @property
    def interest_share(self) -> Optional[float]:
        """Interest-bearing debt in percent of the assets, where the accounts split it."""
        b = self.balance
        if b is None or not b.total_assets_pkr_bn or not b.debt_split_known:
            return None
        if b.interest_bearing_debt_pkr_bn is None:
            return None
        return b.interest_bearing_debt_pkr_bn / b.total_assets_pkr_bn * 100

    @property
    def cash_share(self) -> Optional[float]:
        """Cash from operations for each rupee of profit, over the years on file."""
        years = [
            (c.operating_cash_flow_pkr_bn, c.net_income_pkr_bn)
            for c in self.cash
            if c.operating_cash_flow_pkr_bn is not None and c.net_income_pkr_bn is not None
        ]
        profit = sum(p for _, p in years)
        return sum(c for c, _ in years) / profit if years and profit > 0 else None

    @property
    def overdue_share(self) -> Optional[float]:
        """Overdue energy bills (circular debt) in percent of the assets."""
        b = self.balance
        if b is None or b.overdue_energy_receivables_pkr_bn is None or not b.total_assets_pkr_bn:
            return None
        return b.overdue_energy_receivables_pkr_bn / b.total_assets_pkr_bn * 100


def load_extra(research_dir: Path) -> dict[str, AccountsFile]:
    """The extra files by symbol; one that cannot be read is skipped with a warning."""
    out = {}
    for path in sorted((Path(research_dir) / FOLDER).glob("*.json")):
        try:
            file = AccountsFile.model_validate_json(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValidationError) as exc:
            logger.warning(f"Skipping {path.name}: {exc}")
            continue
        if file.symbol.upper() == path.stem.upper():
            out[file.symbol.upper()] = file
        else:
            logger.warning(f"Skipping {path.name}: it is about {file.symbol}")
    return out


def company_accounts(
    reports: Iterable[ResearchReport], extra: Optional[AccountsFile] = None
) -> Accounts:
    """The newest balance sheet and the cash of the newest years, from all sources."""
    parts = [(r.balance_sheet, r.cash_flow, r.data_gaps) for r in reports]
    if extra is not None:
        parts.append((extra.balance_sheet, extra.cash_flow, extra.data_gaps))
    dated = [(b.period_end, i) for i, (b, _, _) in enumerate(parts) if b.period_end is not None]
    balance: Optional[BalanceSheet] = None
    gaps: list[str] = []
    if dated:
        balance, _, gaps = parts[max(dated)[1]]
    cash = max(
        (c for _, c, _ in parts if any(y.period_end for y in c)),
        key=lambda c: max(y.period_end for y in c if y.period_end),
        default=[],
    )
    newest = sorted(cash, key=lambda y: y.period_end or dt.date.min, reverse=True)
    return Accounts(balance, newest, list(gaps))
