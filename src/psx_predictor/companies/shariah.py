"""Shariah screening ratios as PSX published them, and how close each one is to its limit."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from psx_predictor.config.loader import find_default_config_dir

SHARIAH_FILENAME = "shariah_screen.yaml"
# A new list comes every six months; a month of grace for the notice and the typing.
OLD_AFTER_DAYS = 213
# Within this share of the limit a small change is enough to cross it.
NEAR = 0.85

NAMES = {
    "debt": "Interest-bearing debt",
    "investments": "Non-compliant investments",
    "income": "Non-compliant income",
    "illiquid": "Illiquid assets",
}


@dataclass(frozen=True)
class Ratio:
    """One ratio of a company against its limit, both in percent."""

    key: str
    value: float
    limit: float

    @property
    def name(self) -> str:
        return NAMES[self.key]

    @property
    def is_minimum(self) -> bool:
        return self.key == "illiquid"

    @property
    def state(self) -> str:
        """'fine', 'near' the limit or 'over' it."""
        if self.is_minimum:
            return "over" if self.value < self.limit else "fine"
        if self.value >= self.limit:
            return "over"
        return "near" if self.value >= NEAR * self.limit else "fine"


@dataclass(frozen=True)
class ShariahList:
    """The screening list of one PSX notice."""

    notice: str
    published: dt.date
    in_force: dt.date
    accounts_to: dt.date
    source: str
    ratios: dict[str, list[Ratio]]
    remarks: dict[str, str]

    def warning(self, today: dt.date) -> Optional[str]:
        if (today - self.in_force).days <= OLD_AFTER_DAYS:
            return None
        return (
            f"The Shariah screening list is from {self.published}. PSX publishes a new one twice "
            f"a year. Update config/{SHARIAH_FILENAME}."
        )

    def debt(self, symbol: str) -> Optional[float]:
        """Interest-bearing debt in percent of the assets."""
        return next((r.value for r in self.ratios.get(symbol, []) if r.key == "debt"), None)


def load_shariah(file: Optional[Path] = None) -> ShariahList:
    path = file or find_default_config_dir() / SHARIAH_FILENAME
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    limits = {k: float(v) for k, v in raw["limits"].items()}
    dates = {
        k: dt.date.fromisoformat(str(raw[k])) for k in ("published", "in_force", "accounts_to")
    }
    ratios = {
        str(symbol): [Ratio(k, float(own[k]), limits[k]) for k in NAMES if own.get(k) is not None]
        for symbol, own in raw["companies"].items()
    }
    remarks = {str(k): str(v) for k, v in (raw.get("remarks") or {}).items()}
    return ShariahList(
        str(raw["notice"]), **dates, source=str(raw["source"]), ratios=ratios, remarks=remarks
    )
