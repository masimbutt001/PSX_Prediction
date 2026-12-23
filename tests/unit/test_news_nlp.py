"""Unit tests for Phase 12: News Classification, Entity Matching, and Sentiment NLP."""

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from psx_predictor.cli.main import app
from psx_predictor.dashboard.data import load_news
from psx_predictor.news.classifier import EventCategory, EventClassifier
from psx_predictor.news.entity_matcher import EntityMatcher
from psx_predictor.news.processor import NewsNLPProcessor
from psx_predictor.news.relevance import scope_of
from psx_predictor.news.sentiment import FinancialSentimentAnalyzer
from psx_predictor.storage.parquet_io import read_parquet, write_parquet_atomic


@pytest.fixture
def temp_storage(tmp_path: Path) -> dict[str, Path]:
    paths = {
        "raw_news": tmp_path / "raw" / "news",
        "raw_announcements": tmp_path / "raw" / "announcements",
        "processed_news": tmp_path / "processed" / "news",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


class TestEntityMatcher:
    def test_official_names_and_aliases(self) -> None:
        matcher = EntityMatcher()

        # OGDC variations
        assert matcher.match(
            "Oil & Gas Development Company Limited announced quarterly accounts"
        ) == ["OGDC"]
        assert matcher.match("OGDCL reports new production milestone") == ["OGDC"]
        assert matcher.match("Oil and Gas Development discovered gas") == ["OGDC"]

        # PPL & Hubco & Engro
        assert matcher.match("Pakistan Petroleum partners with Hubco on green energy") == [
            "HUBC",
            "PPL",
        ]
        assert matcher.match("Engro Corp and Fauji Fertilizer in discussion") == ["ENGROH", "FFC"]

    def test_avoid_common_word_false_positives(self) -> None:
        matcher = EntityMatcher()

        # "luck" as lowercase noun should NOT match LUCK ticker
        assert matcher.match("Wish you good luck on your trading journey today") == []

        # "system" as lowercase word should NOT match SYS ticker
        assert matcher.match("The operating system update was applied successfully") == []

        # But uppercase tickers or explicit company names DO match
        assert matcher.match("LUCK expands clinker production capacity") == ["LUCK"]
        assert matcher.match("Lucky Cement posts record export numbers") == ["LUCK"]
        assert matcher.match("SYS signs $20M export contract in Gulf") == ["SYS"]
        assert matcher.match("Systems Limited board meeting on Monday") == ["SYS"]


class TestEventClassifier:
    def test_all_event_categories(self) -> None:
        classifier = EventClassifier()

        cat, conf = classifier.classify(
            "OGDC reports quarterly profit after tax of PKR 45 billion and higher EPS"
        )
        assert cat == EventCategory.EARNINGS.value
        assert conf >= 0.6

        cat, conf = classifier.classify("FFC declares interim cash dividend of PKR 5.50 per share")
        assert cat == EventCategory.DIVIDEND.value

        cat, conf = classifier.classify("Company announces 15% bonus shares for shareholders")
        assert cat == EventCategory.BONUS_ISSUE.value

        cat, conf = classifier.classify(
            "Hydrocarbon discovery of gas and condensate with flow rate of 20 MMSCFD"
        )
        assert cat == EventCategory.DISCOVERY.value

        cat, conf = classifier.classify(
            "Temporary plant shutdown for annual maintenance turnaround"
        )
        assert cat == EventCategory.PRODUCTION_CHANGE.value

        cat, conf = classifier.classify(
            "SECP issues directive and show-cause notice regarding insider trading"
        )
        assert cat == EventCategory.REGULATORY.value

        cat, conf = classifier.classify(
            "SBP Monetary Policy Committee keeps policy rate unchanged as CPI inflation eases"
        )
        assert cat == EventCategory.MACRO_INTEREST_RATE.value

        cat, conf = classifier.classify("Local trade delegation visits international exhibition")
        assert cat == EventCategory.OTHER.value


class TestFinancialSentimentAnalyzer:
    def test_positive_sentiment(self) -> None:
        analyzer = FinancialSentimentAnalyzer()
        res = analyzer.analyze("Record profit surge and dividend increase boost investor optimism")
        assert res.score > 0.10
        assert res.label == "POSITIVE"
        assert "profit surge" in res.positive_tokens
        assert "dividend increase" in res.positive_tokens

    def test_negative_sentiment(self) -> None:
        analyzer = FinancialSentimentAnalyzer()
        res = analyzer.analyze(
            "Massive slump and sharp loss as plant shutdown causes severe revenue plunge"
        )
        assert res.score < -0.10
        assert res.label == "NEGATIVE"
        assert "loss" in res.negative_tokens
        assert "revenue plunge" in res.negative_tokens

    def test_negation_awareness(self) -> None:
        analyzer = FinancialSentimentAnalyzer()

        # "not a loss" should NOT be classified as negative
        res_not_loss = analyzer.analyze("Company confirmed it did not suffer a loss")
        assert res_not_loss.score >= 0.0

        # "no dividend" should NOT be classified as positive
        res_no_div = analyzer.analyze("Board decided on no dividend for the second quarter")
        assert res_no_div.score <= 0.0

    def test_neutral_sentiment(self) -> None:
        analyzer = FinancialSentimentAnalyzer()
        res = analyzer.analyze("The annual general meeting of shareholders will be held in Karachi")
        assert res.label == "NEUTRAL"
        assert abs(res.score) < 0.05


class TestNewsNLPProcessor:
    def test_end_to_end_processing_and_deduplication(self, temp_storage: dict[str, Path]) -> None:
        # 1. Create synthetic raw news
        news_df = pd.DataFrame(
            [
                {
                    "article_id": "art_001",
                    "source": "Business Recorder",
                    "headline": "OGDC discovers major hydrocarbon reserves in Sindh",
                    "summary": "Gas discovery test flow rate reached 18 MMSCFD.",
                    "url": "https://brecorder.com/1",
                    "published_at": "2026-09-10T10:00:00",
                },
                {
                    "article_id": "art_002",
                    "source": "Dawn Business",
                    "headline": "SBP keeps policy rate steady amid inflation decline",
                    "summary": "Monetary policy committee maintains rate at 15 percent.",
                    "url": "https://dawn.com/2",
                    "published_at": "2026-09-10T11:00:00",
                },
            ]
        )
        write_parquet_atomic(news_df, temp_storage["raw_news"] / "news.parquet")

        # 2. Create synthetic raw announcements
        ann_df = pd.DataFrame(
            [
                {
                    "announcement_id": "ann_001",
                    "symbol": "PPL",
                    "company_name": "Pakistan Petroleum Limited",
                    "title": "Financial Results for year ended June 30, 2026 with cash dividend",
                    "announcement_date": "2026-09-10",
                    "announcement_time": "3:00 PM",
                    "document_url": "https://dps.psx.com.pk/1.pdf",
                    "source": "PSX DPS",
                }
            ]
        )
        write_parquet_atomic(ann_df, temp_storage["raw_announcements"] / "announcements.parquet")

        # 3. Process
        processor = NewsNLPProcessor(storage_paths=temp_storage)
        res1 = processor.process_all(dry_run=False)

        assert res1.total_news_inspected == 2
        assert res1.total_announcements_inspected == 1
        assert res1.new_signals_created == 3
        assert res1.duplicates_skipped == 0

        signals_file = temp_storage["processed_news"] / "news_signals.parquet"
        assert signals_file.exists()
        sig_df1 = read_parquet(signals_file)
        assert len(sig_df1) == 3

        # Check art_001 entity and category
        art1_sig = [s for s in res1.signals if s.raw_id == "art_001"][0]
        assert "OGDC" in art1_sig.matched_symbols
        assert art1_sig.event_category == EventCategory.DISCOVERY.value
        assert art1_sig.sentiment_label == "POSITIVE"

        # Check ann_001 category
        ann1_sig = [s for s in res1.signals if s.raw_id == "ann_001"][0]
        assert ann1_sig.primary_symbol == "PPL"
        assert ann1_sig.event_category in (
            EventCategory.DIVIDEND.value,
            EventCategory.EARNINGS.value,
        )

        # 4. Re-run: verify 100% deduplication
        res2 = processor.process_all(dry_run=False)
        assert res2.new_signals_created == 0
        assert res2.duplicates_skipped == 3
        sig_df2 = read_parquet(signals_file)
        assert len(sig_df2) == 3  # Zero duplicate rows written


class TestCLIIntegration:
    def test_cli_news_process_and_status(self) -> None:
        runner = CliRunner()
        res_dry = runner.invoke(app, ["news", "process", "--dry-run"])
        assert res_dry.exit_code == 0
        assert "News NLP Signal Extraction Summary" in res_dry.stdout

        res_status = runner.invoke(app, ["news", "status"])
        assert res_status.exit_code == 0
        assert "Storage Status" in res_status.stdout
        assert "Processed" in res_status.stdout


class TestHeadlineReading:
    """Direction words need their subject: what rises or falls decides good or bad."""

    @pytest.mark.parametrize(
        "headline",
        [
            "PSX: volatility at bourse, KSE-100 down over 600 points",
            "Profit-taking drags PSX below 178,000",
            "Stocks falter on geopolitical uncertainty",
            "Stocks end lower as political uncertainty halts recovery",
            "Tranche fails to lift sentiment on PSX",
            "Petrol price up Re1 per litre, diesel rate remains unchanged",
            "November inflation edges up to 9.7pc",
            "Trade deficit widens by 26pc",
            "High energy costs hit export growth",
            "Company profit falls 20pc in first quarter",
        ],
    )
    def test_bad_news(self, headline: str) -> None:
        assert FinancialSentimentAnalyzer().analyze(headline).label == "NEGATIVE", headline

    @pytest.mark.parametrize(
        "headline",
        [
            "PSX: stocks trade in green, KSE-100 up 400 points",
            "PSX edges higher amid geopolitical uncertainty",
            "Stocks recover after political uncertainty eases",
            "PSX bounces back after overnight losses",
            "Short-term inflation falls to 9.9pc",
            "Govt cuts petrol price by Rs3 per litre, keeps diesel rate unchanged",
            "Textile exports rise 6.35pc in July-October",
            "Current account deficit narrows sharply",
            "Company makes gas and condensate discovery in Attock district",
        ],
    )
    def test_good_news(self, headline: str) -> None:
        assert FinancialSentimentAnalyzer().analyze(headline).label == "POSITIVE", headline

    @pytest.mark.parametrize(
        "headline",
        [
            "State Bank keeps policy rate unchanged at 12pc",
            "PSX: volatility at bourse, KSE-100 settles flat",
            "Govt raises Rs689bn via treasury bills",
            "Company to set up LPG storage, bottling plant",
            "Car imports surge amid lack of clarity on auto policy",
            "Bank says no talks held on new branches",
        ],
    )
    def test_neutral_news(self, headline: str) -> None:
        assert FinancialSentimentAnalyzer().analyze(headline).label == "NEUTRAL", headline


class TestSubjectsAndScope:
    def test_market_report_only_mentions_companies(self) -> None:
        body = "The KSE-100 lost 600 points. OGDC, PPL and Hubco pulled the index down."
        got = EntityMatcher().find_subjects("PSX: KSE-100 down over 600 points", body)
        assert got.about == []
        assert {"OGDC", "PPL", "HUBC"} <= set(got.mentioned)

    def test_headline_company_is_the_subject(self) -> None:
        got = EntityMatcher().find_subjects("OGDC finds gas in Attock", "PPL is a partner.")
        assert got.about == ["OGDC"]
        assert "PPL" in got.mentioned

    def test_company_named_in_the_opening_lines(self) -> None:
        got = EntityMatcher().find_subjects(
            "Coal terminal holds back royalties",
            "Pakistan International Bulk Terminal Limited (PIBTL) has unpaid dues.",
        )
        assert got.about == ["PIBTL"]

    def test_lookalike_names_are_not_matched(self) -> None:
        m = EntityMatcher()
        assert m.match("Teams announce signings for HBL PSL 12") == []
        assert m.match("The bank is a subsidiary of Habib Bank AG Zurich") == []
        assert m.match("Pakistan Petroleum Dealers Association warns of a strike") == []
        assert m.match("Pakistan Exploration Limited (PEL) sent no data. PEL has dues.") == []
        assert m.match("Pak Elektron Limited (PEL) sells more fridges") == ["PAEL"]

    @pytest.mark.parametrize(
        ("headline", "body", "scope"),
        [
            ("PSX: buying at bourse", "", "MARKET"),
            ("Stocks recover after a weak start", "KARACHI: The KSE-100 index rose.", "MARKET"),
            ("Stocks recover after a weak start", "NEW YORK: The Nasdaq rose.", "OTHER"),
            ("Inflation edges up to 9.7pc", "ISLAMABAD: Prices rose in Pakistan.", "MARKET"),
            ("Indian shares end higher", "", "OTHER"),
            ("US consumer inflation slows", "", "OTHER"),
            ("Gold price per tola falls in Pakistan", "", "OTHER"),
            ("Liam Livingstone joins Karachi Kings for PSL 12", "", "OTHER"),
        ],
    )
    def test_scope(self, headline: str, body: str, scope: str) -> None:
        assert scope_of(headline, body, []) == scope


class TestNoticeTitles:
    @pytest.mark.parametrize(
        ("title", "category"),
        [
            ("Financial Results for the Quarter Ended 2026-09-30", "EARNINGS"),
            ("Board Meeting Other Than Financial Results", "BOARD_MEETING"),
            ("Board Meeting for announcement of Financial Results", "BOARD_MEETING"),
            ("Transmission of Quarterly Report for the Period Ended 30-09-2026", "REPORT_FILED"),
            ("Credit of final cash dividend", "ADMIN"),
            ("Notice of Corporate Briefing Session", "ADMIN"),
            ("Financial Results for the Quarter Ended September 30, 2026 REVOKED", "ADMIN"),
            ("Gas/Condensate Discovery at Bitrisim NorthWest-1", "DISCOVERY"),
        ],
    )
    def test_category(self, title: str, category: str) -> None:
        assert EventClassifier().classify_notice(title)[0] == category


def test_stored_signals_are_read_again_when_the_rules_change(
    temp_storage: dict[str, Path],
) -> None:
    news = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "source": "Dawn",
                "headline": "PSX: KSE-100 down 600 points",
                "summary": "OGDC and PPL fell.",
                "published_at": "2026-12-01T17:00:00+05:00",
            }
        ]
    )
    write_parquet_atomic(news, temp_storage["raw_news"] / "news.parquet")
    old = pd.DataFrame(
        [
            {
                "signal_id": "old",
                "raw_id": "a1",
                "headline": "PSX: KSE-100 down 600 points",
                "matched_symbols": ["OGDC", "PPL"],
                "primary_symbol": "OGDC",
                "sentiment_label": "POSITIVE",
            }
        ]
    )
    signals = temp_storage["processed_news"] / "news_signals.parquet"
    write_parquet_atomic(old, signals)
    res = NewsNLPProcessor(storage_paths=temp_storage).process_all()
    assert res.reread and res.new_signals_created == 1
    row = read_parquet(signals).iloc[0]
    assert row["sentiment_label"] == "NEGATIVE"
    assert row["primary_symbol"] is None
    assert list(row["mentioned_symbols"]) == ["OGDC", "PPL"]

    # The market report shows on the stock's page as a mention, and in the general list.
    of_stock = load_news(temp_storage, symbol="OGDC")
    assert bool(of_stock["only_mentioned"].iloc[0])
    assert len(load_news(temp_storage)) == 1
