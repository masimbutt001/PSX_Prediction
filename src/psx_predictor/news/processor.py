"""NLP processing pipeline transforming raw text into structured quantitative signals."""

import datetime
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from loguru import logger
from pydantic import BaseModel, Field

from psx_predictor.companies.figures import load_figures
from psx_predictor.companies.group import load_group
from psx_predictor.companies.notices import load_notices
from psx_predictor.companies.results import result_notes
from psx_predictor.config.loader import load_config
from psx_predictor.news.calendar import PKT_TZ
from psx_predictor.news.classifier import ROUTINE_NOTICES, EventCategory, EventClassifier
from psx_predictor.news.entity_matcher import EntityMatcher
from psx_predictor.news.relevance import COMPANY, scope_of
from psx_predictor.news.sentiment import FinancialSentimentAnalyzer
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic
from psx_predictor.storage.paths import ensure_directories

# Raise this when the reading rules change: every stored item is then read again.
RULES_VERSION = 2


def compute_signal_id(raw_id: str, primary_symbol: str, category: str) -> str:
    """Compute deterministic SHA256 identifier for a processed news signal."""
    raw_key = f"{raw_id.strip()}:{primary_symbol.strip().upper()}:{category.strip().upper()}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class ProcessedNewsSignal(BaseModel):
    """Structured quantitative signal extracted from financial news or company notices."""

    signal_id: str = Field(default="")
    raw_id: str
    source: str
    published_at: str
    headline: str
    # Companies the item is about, and companies it only names (a market report's list).
    matched_symbols: list[str] = Field(default_factory=list)
    mentioned_symbols: list[str] = Field(default_factory=list)
    primary_symbol: Optional[str] = None
    # COMPANY, MARKET (PSX and the Pakistani economy) or OTHER (not relevant here).
    scope: str = COMPANY
    event_category: str
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    sentiment_label: str  # "POSITIVE", "NEGATIVE", "NEUTRAL"
    confidence: float = Field(ge=0.0, le=1.0)
    positive_tokens: list[str] = Field(default_factory=list)
    negative_tokens: list[str] = Field(default_factory=list)
    # One sentence with the numbers behind the notice, for results.
    detail: str = ""
    rules_version: int = RULES_VERSION
    processed_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )

    def model_post_init(self, __context: Any) -> None:
        if not self.signal_id:
            sym_key = self.primary_symbol or "MACRO"
            self.signal_id = compute_signal_id(
                raw_id=self.raw_id,
                primary_symbol=sym_key,
                category=self.event_category,
            )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


@dataclass
class NLPProcessingResult:
    """Summary of batch NLP extraction execution."""

    total_news_inspected: int = 0
    total_announcements_inspected: int = 0
    new_signals_created: int = 0
    duplicates_skipped: int = 0
    reread: bool = False  # the rules changed, so all stored items were read again
    scope_distribution: dict[str, int] = field(default_factory=dict)
    symbol_distribution: dict[str, int] = field(default_factory=dict)
    category_distribution: dict[str, int] = field(default_factory=dict)
    sentiment_distribution: dict[str, int] = field(default_factory=dict)
    results_read: int = 0  # results notices whose tag comes from the earnings per share
    signals: list[ProcessedNewsSignal] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_news_inspected": self.total_news_inspected,
            "total_announcements_inspected": self.total_announcements_inspected,
            "new_signals_created": self.new_signals_created,
            "duplicates_skipped": self.duplicates_skipped,
            "reread": self.reread,
            "scope_distribution": self.scope_distribution,
            "symbol_distribution": self.symbol_distribution,
            "category_distribution": self.category_distribution,
            "sentiment_distribution": self.sentiment_distribution,
        }


class NewsNLPProcessor:
    """Extracts entities, event categories, and sentiment signals from raw texts."""

    def __init__(self, storage_paths: Optional[dict[str, Path]] = None) -> None:
        if storage_paths is None:
            cfg = load_config()
            self.storage_paths = ensure_directories(cfg.settings.data_dir)
        else:
            self.storage_paths = storage_paths

        self.matcher = EntityMatcher()
        self.classifier = EventClassifier()
        self.sentiment = FinancialSentimentAnalyzer()

        self.news_file = self.storage_paths["raw_news"] / "news.parquet"
        self.announcements_file = self.storage_paths["raw_announcements"] / "announcements.parquet"
        self.signals_file = self.storage_paths["processed_news"] / "news_signals.parquet"

    def process_all(self, dry_run: bool = False) -> NLPProcessingResult:
        """Turn raw news and PSX notices into signals.

        Only new items are read, unless the reading rules changed since the stored signals
        were made (RULES_VERSION); then everything is read again from the raw files.
        """
        result = NLPProcessingResult()
        existing = self._existing_signals()
        if not existing.empty and not self._is_current(existing):
            logger.info("News rules changed: reading all stored news and notices again")
            result.reread = True
            existing = existing.iloc[0:0]
        done = set(existing["raw_id"].astype(str)) if "raw_id" in existing.columns else set()

        for signal in [*self._read_news(result, done), *self._read_notices(result, done)]:
            result.signals.append(signal)
            result.new_signals_created += 1
            sym_key = signal.primary_symbol or "MACRO/GENERAL"
            for counts, key in (
                (result.symbol_distribution, sym_key),
                (result.scope_distribution, signal.scope),
                (result.category_distribution, signal.event_category),
                (result.sentiment_distribution, signal.sentiment_label),
            ):
                counts[key] = counts.get(key, 0) + 1

        combined = existing
        if result.signals:
            new_df = pd.DataFrame([s.to_dict() for s in result.signals])
            combined = new_df if existing.empty else pd.concat([existing, new_df])
            combined = combined.drop_duplicates(subset=["raw_id"], keep="last")
        combined, changed = self._add_results(combined.reset_index(drop=True), result)
        if (result.signals or changed) and not dry_run:
            write_parquet_atomic(combined, self.signals_file)
            logger.info(f"Wrote {len(result.signals)} new signals to {self.signals_file}")
        return result

    def _add_results(
        self, signals: pd.DataFrame, result: NLPProcessingResult
    ) -> tuple[pd.DataFrame, bool]:
        """Tag results notices by the earnings per share against a year before.

        Done on every run, because PSX may fill in the numbers after the notice.
        """
        if signals.empty:
            return signals, False
        today = datetime.datetime.now(PKT_TZ).date()
        figures = load_figures(self.storage_paths)
        group = load_group(self.storage_paths, figures)
        notes = result_notes(figures, load_notices(self.storage_paths), today, group)
        out = signals.copy()
        if "detail" not in out.columns:
            out["detail"] = ""
        out["detail"] = out["detail"].fillna("")
        changed = False
        for i, raw_id in out["raw_id"].astype(str).items():
            note = notes.get(raw_id)
            if note is None:
                continue
            result.results_read += 1
            if out.at[i, "detail"] != note.text:
                out.at[i, "sentiment_score"] = note.score
                out.at[i, "sentiment_label"] = note.label
                out.at[i, "confidence"] = 0.95
                out.at[i, "detail"] = note.text
                changed = True
        return out, changed

    def _existing_signals(self) -> pd.DataFrame:
        return read_parquet(self.signals_file) if self.signals_file.exists() else pd.DataFrame()

    @staticmethod
    def _is_current(signals: pd.DataFrame) -> bool:
        if "rules_version" not in signals.columns:
            return False
        return bool((signals["rules_version"].fillna(0) >= RULES_VERSION).all())

    def _read_news(self, result: NLPProcessingResult, done: set[str]) -> list[ProcessedNewsSignal]:
        """Signals for RSS articles not read before."""
        out: list[ProcessedNewsSignal] = []
        if not self.news_file.exists():
            return out
        news_df = read_parquet(self.news_file)
        result.total_news_inspected = len(news_df)
        for row in news_df.to_dict("records"):
            raw_id = str(row.get("article_id", ""))
            if raw_id in done:
                result.duplicates_skipped += 1
                continue
            done.add(raw_id)
            headline = str(row.get("headline") or "")
            body = str(row.get("summary") or "")
            companies = self.matcher.find_subjects(headline, body)
            category, cat_conf = self.classifier.classify(headline)
            if category == EventCategory.OTHER.value and companies.about:
                category, cat_conf = self.classifier.classify(f"{headline}. {body[:300]}")
            sent = self.sentiment.analyze(headline)
            out.append(
                ProcessedNewsSignal(
                    raw_id=raw_id,
                    source=str(row.get("source") or "RSS"),
                    published_at=str(row.get("published_at") or ""),
                    headline=headline,
                    matched_symbols=companies.about,
                    mentioned_symbols=companies.mentioned,
                    primary_symbol=companies.about[0] if companies.about else None,
                    scope=scope_of(headline, body, companies.about),
                    event_category=category,
                    sentiment_score=sent.score,
                    sentiment_label=sent.label,
                    confidence=round((cat_conf + sent.confidence) / 2.0, 2),
                    positive_tokens=sent.positive_tokens,
                    negative_tokens=sent.negative_tokens,
                )
            )
        return out

    def _read_notices(
        self, result: NLPProcessingResult, done: set[str]
    ) -> list[ProcessedNewsSignal]:
        """Signals for PSX company notices not read before."""
        out: list[ProcessedNewsSignal] = []
        if not self.announcements_file.exists():
            return out
        ann_df = read_parquet(self.announcements_file)
        result.total_announcements_inspected = len(ann_df)
        for row in ann_df.to_dict("records"):
            raw_id = str(row.get("announcement_id", ""))
            if raw_id in done:
                result.duplicates_skipped += 1
                continue
            done.add(raw_id)
            title = str(row.get("title") or "")
            sym = str(row.get("symbol") or "").upper()
            category, cat_conf = self.classifier.classify_notice(title)
            # Meetings, payments and filed reports say nothing good or bad by themselves.
            sent = self.sentiment.analyze("" if category in ROUTINE_NOTICES else title)
            others = [s for s in self.matcher.match(title) if s != sym]
            out.append(
                ProcessedNewsSignal(
                    raw_id=raw_id,
                    source="PSX DPS",
                    published_at=(
                        f"{row.get('announcement_date') or ''} {row.get('announcement_time') or ''}"
                    ).strip(),
                    headline=title,
                    matched_symbols=[sym, *others] if sym else others,
                    primary_symbol=sym or None,
                    scope=COMPANY,
                    event_category=category,
                    sentiment_score=sent.score,
                    sentiment_label=sent.label,
                    confidence=round((cat_conf + sent.confidence) / 2.0, 2),
                    positive_tokens=sent.positive_tokens,
                    negative_tokens=sent.negative_tokens,
                )
            )
        return out
