"""`psx news ...`: collect and read news and PSX notices."""

from typing import Annotated, Optional

import typer
from rich import box
from rich.panel import Panel
from rich.table import Table

from psx_predictor.cli.common import console
from psx_predictor.config.loader import load_config
from psx_predictor.storage.parquet_io import read_parquet
from psx_predictor.storage.paths import get_storage_paths

news_app = typer.Typer(help="Collect and inspect financial news and PSX announcements")


@news_app.command("fetch")
def news_fetch(
    source: Annotated[
        str,
        typer.Option(
            "--source",
            "-s",
            help="Collection source: 'all', 'rss', or 'dps'",
        ),
    ] = "all",
    symbol: Annotated[
        Optional[str],
        typer.Option(
            "--symbol",
            help="Optional ticker symbol for DPS announcements (e.g. OGDC)",
        ),
    ] = None,
    count: Annotated[
        int,
        typer.Option(
            "--count",
            "-c",
            help="Number of announcements to query from DPS (default: 50)",
        ),
    ] = 50,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Fetch and parse without persisting to storage",
        ),
    ] = False,
) -> None:
    """Fetch raw financial news feeds and/or PSX official corporate announcements."""
    from psx_predictor.news.dps_announcements import DPSAnnouncementsCollector
    from psx_predictor.news.rss_collector import RSSNewsCollector

    src_lower = source.strip().lower()
    if src_lower not in ("all", "rss", "dps"):
        console.print(
            f"[bold red]Unknown source:[/bold red] '{source}'. Choose 'all', 'rss', or 'dps'."
        )
        raise typer.Exit(code=1)

    console.print(
        f"Starting news & announcements ingestion | Source: [yellow]'{source}'[/yellow] | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    if src_lower in ("all", "rss"):
        console.print("[bold cyan]Fetching Financial News RSS Feeds...[/bold cyan]")
        rss_col = RSSNewsCollector()
        rss_res = rss_col.fetch_all(dry_run=dry_run)

        table = Table(title="RSS Financial News Collection Summary", box=box.ROUNDED)
        table.add_column("Feed Source", style="cyan")
        table.add_column("Items Extracted", justify="right")

        for feed_name, n_items in rss_res.feed_stats.items():
            table.add_row(feed_name, str(n_items))

        table.add_section()
        table.add_row(
            "[bold white]Total Fetched[/bold white]",
            f"[bold]{rss_res.total_fetched}[/bold]",
        )
        table.add_row(
            "[bold green]New Added (Deduplicated)[/bold green]",
            f"[bold green]{rss_res.new_articles_added}[/bold green]",
        )
        table.add_row(
            "[dim yellow]Duplicates Skipped[/dim yellow]",
            f"[dim yellow]{rss_res.duplicates_skipped}[/dim yellow]",
        )
        console.print(table)

        if rss_res.articles:
            preview_table = Table(title="Latest Articles Preview", box=box.SIMPLE_HEAVY)
            preview_table.add_column("Source", style="cyan")
            preview_table.add_column("Headline", style="white")
            preview_table.add_column("Published", style="dim")

            for art in rss_res.articles[:5]:
                preview_table.add_row(art.source, art.headline[:70], art.published_at[:19])
            console.print(preview_table)

    if src_lower in ("all", "dps"):
        sym_str = f" for '{symbol.upper()}'" if symbol else " across universe"
        console.print(
            f"[bold cyan]Fetching Official PSX Corporate Announcements{sym_str}...[/bold cyan]"
        )
        dps_col = DPSAnnouncementsCollector()
        dps_res = dps_col.fetch_announcements(symbol=symbol, count=count, dry_run=dry_run)

        dps_table = Table(title="PSX DPS Announcements Summary", box=box.ROUNDED)
        dps_table.add_column("Metric", style="cyan")
        dps_table.add_column("Value", justify="right", style="bold white")

        dps_table.add_row("Symbol Filter", str(dps_res.symbol_filter or "ALL"))
        dps_table.add_row("Total Fetched from DPS", str(dps_res.total_fetched))
        dps_table.add_row(
            "[bold green]New Announcements Added[/bold green]",
            f"[bold green]{dps_res.new_announcements_added}[/bold green]",
        )
        dps_table.add_row(
            "[dim yellow]Duplicates Skipped[/dim yellow]",
            f"[dim yellow]{dps_res.duplicates_skipped}[/dim yellow]",
        )
        console.print(dps_table)

        if dps_res.announcements:
            ann_preview = Table(title="Recent PSX Announcements Preview", box=box.SIMPLE_HEAVY)
            ann_preview.add_column("Date/Time", style="dim")
            ann_preview.add_column("Symbol", style="bold yellow")
            ann_preview.add_column("Company", style="cyan")
            ann_preview.add_column("Subject / Title", style="white")
            ann_preview.add_column("Doc", justify="center")

            for ann in dps_res.announcements[:5]:
                has_doc = "[green]PDF[/green]" if ann.document_url else "[dim]-[/dim]"
                ann_preview.add_row(
                    f"{ann.announcement_date} {ann.announcement_time}",
                    ann.symbol,
                    ann.company_name[:25],
                    ann.title[:45],
                    has_doc,
                )
            console.print(ann_preview)


@news_app.command("process")
def news_process(
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Extract NLP signals without persisting to storage",
        ),
    ] = False,
) -> None:
    """Extract entities, event categories, and financial sentiment from collected texts."""
    from psx_predictor.news.processor import NewsNLPProcessor

    console.print(
        "Starting news & announcements NLP signal extraction | "
        f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'}"
    )

    processor = NewsNLPProcessor()
    res = processor.process_all(dry_run=dry_run)

    # 1. Summary table
    table = Table(title="News NLP Signal Extraction Summary", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold white")

    table.add_row("Raw News Articles Inspected", str(res.total_news_inspected))
    table.add_row("Raw Announcements Inspected", str(res.total_announcements_inspected))
    table.add_row(
        "[bold green]New Structured Signals Created[/bold green]",
        f"[bold green]{res.new_signals_created}[/bold green]",
    )
    table.add_row(
        "[dim yellow]Duplicates Skipped[/dim yellow]",
        f"[dim yellow]{res.duplicates_skipped}[/dim yellow]",
    )
    console.print()
    console.print(table)

    # 2. Event category breakdown
    if res.category_distribution:
        cat_table = Table(title="Event Categories Breakdown", box=box.ROUNDED)
        cat_table.add_column("Event Category", style="bold magenta")
        cat_table.add_column("Occurrences", justify="right", style="white")

        for cat, count in sorted(
            res.category_distribution.items(), key=lambda x: x[1], reverse=True
        ):
            cat_table.add_row(cat, str(count))
        console.print()
        console.print(cat_table)

    # 3. Sentiment breakdown
    if res.sentiment_distribution:
        sent_table = Table(title="Sentiment Polarity Breakdown", box=box.ROUNDED)
        sent_table.add_column("Sentiment Label", style="bold white")
        sent_table.add_column("Signals Count", justify="right")

        for label in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
            cnt = res.sentiment_distribution.get(label, 0)
            color = "green" if label == "POSITIVE" else ("red" if label == "NEGATIVE" else "yellow")
            sent_table.add_row(f"[{color}]{label}[/{color}]", f"[{color}]{cnt}[/{color}]")
        console.print()
        console.print(sent_table)

    # 4. Preview sample signals
    if res.signals:
        preview_table = Table(
            title="Sample Processed Signals Preview (Latest 5)", box=box.SIMPLE_HEAVY
        )
        preview_table.add_column("Symbol", style="bold cyan")
        preview_table.add_column("Category", style="magenta")
        preview_table.add_column("Sentiment", justify="center")
        preview_table.add_column("Score", justify="right")
        preview_table.add_column("Headline", style="white")

        for sig in res.signals[:5]:
            color = (
                "green"
                if sig.sentiment_label == "POSITIVE"
                else ("red" if sig.sentiment_label == "NEGATIVE" else "yellow")
            )
            preview_table.add_row(
                sig.primary_symbol or "MACRO",
                sig.event_category,
                f"[{color}]{sig.sentiment_label}[/{color}]",
                f"{sig.sentiment_score:+.2f}",
                sig.headline[:55],
            )
        console.print()
        console.print(preview_table)
        console.print()


@news_app.command("align")
def news_align(
    symbols: Annotated[
        Optional[str],
        typer.Option(
            "--symbols",
            "-s",
            help=(
                "Comma-separated stock symbols (e.g. 'OGDC,PPL') to compute "
                "daily session features for. Defaults to all active universe symbols."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Compute market session alignments without writing to disk",
        ),
    ] = False,
) -> None:
    """Align processed news to PSX market sessions and generate point-in-time daily features."""
    from psx_predictor.news.session_aligner import NewsSessionAligner

    target_syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    console.print(
        Panel.fit(
            "[bold cyan]PSX Market Session News Aligner (Zero Lookahead)[/bold cyan]\n"
            f"Mode: {'[magenta]DRY-RUN[/magenta]' if dry_run else '[green]PERSIST[/green]'} | "
            f"Target Symbols: {', '.join(target_syms) if target_syms else 'All Active Universe'}",
            border_style="cyan",
        )
    )

    aligner = NewsSessionAligner()
    summary = aligner.align_and_persist(target_symbols=target_syms, dry_run=dry_run)

    if summary.total_signals_aligned == 0:
        console.print(
            "[bold yellow]No signals aligned.[/bold yellow] "
            "Please run `psx news fetch` and `psx news process` first."
        )
        return

    # Summary Table
    res_table = Table(title="PSX Market Session Alignment Summary", box=box.ROUNDED)
    res_table.add_column("Metric", style="bold cyan")
    res_table.add_column("Value", justify="right", style="bold green")

    res_table.add_row("Total Signals Aligned", f"{summary.total_signals_aligned:,}")
    res_table.add_row(
        "Intraday Signals (Rolled to Next Window)", f"{summary.intraday_signals_count:,}"
    )
    res_table.add_row("Off-Hours / Pre-Market Signals", f"{summary.after_hours_signals_count:,}")
    res_table.add_row("Trading Sessions Covered", f"{summary.trading_dates_covered}")
    res_table.add_row(
        "Session Date Span", f"{summary.earliest_session} -> {summary.latest_session}"
    )
    res_table.add_row("Daily Feature Records Generated", f"{summary.daily_feature_records:,}")
    res_table.add_row("Symbols Enriched", f"{len(summary.symbols_covered)}")

    console.print()
    console.print(res_table)

    # Breakdown by Session Type
    if summary.session_type_distribution:
        breakdown_table = Table(title="Session Window Distribution", box=box.SIMPLE_HEAVY)
        breakdown_table.add_column("Session Window Type", style="bold magenta")
        breakdown_table.add_column("Signals Count", justify="right", style="cyan")

        for s_type, cnt in sorted(
            summary.session_type_distribution.items(), key=lambda x: x[1], reverse=True
        ):
            breakdown_table.add_row(s_type, str(cnt))

        console.print()
        console.print(breakdown_table)

    console.print(
        "\n[bold green]SUCCESS: Market session alignment completed "
        "with zero lookahead bias![/bold green]\n"
    )


@news_app.command("status")
def news_status() -> None:
    """Display inventory of collected raw news articles and official announcements."""
    cfg = load_config()
    paths = get_storage_paths(cfg.settings.data_dir)
    news_file = paths["raw_news"] / "news.parquet"
    ann_file = paths["raw_announcements"] / "announcements.parquet"
    signals_file = paths["processed_news"] / "news_signals.parquet"
    aligned_file = paths["processed_news"] / "aligned_signals.parquet"
    features_dir = paths.get("features_news", paths["root"] / "features" / "news")
    features_file = features_dir / "daily_news_features.parquet"

    status_table = Table(title="News & Corporate Announcements Storage Status", box=box.ROUNDED)
    status_table.add_column("Dataset", style="bold cyan", no_wrap=True)
    status_table.add_column("File", style="dim", no_wrap=True)
    status_table.add_column("Records", justify="right", style="bold green")
    status_table.add_column("Date Span", justify="center", no_wrap=True)
    status_table.add_column("Entities", justify="center", no_wrap=True)

    if news_file.exists():
        news_df = read_parquet(news_file)
        n_news = len(news_df)
        news_span = (
            f"{news_df['published_at'].min()[:10]} -> {news_df['published_at'].max()[:10]}"
            if not news_df.empty and "published_at" in news_df.columns
            else "N/A"
        )
        n_src = (
            str(news_df["source"].nunique())
            if not news_df.empty and "source" in news_df.columns
            else "0"
        )
        status_table.add_row(
            "Financial RSS News", news_file.name, str(n_news), news_span, f"{n_src} sources"
        )
    else:
        status_table.add_row("Financial RSS News", news_file.name, "0", "N/A", "0 sources")

    if ann_file.exists():
        ann_df = read_parquet(ann_file)
        n_ann = len(ann_df)
        ann_span = (
            f"{ann_df['announcement_date'].min()} -> {ann_df['announcement_date'].max()}"
            if not ann_df.empty and "announcement_date" in ann_df.columns
            else "N/A"
        )
        n_sym = (
            str(ann_df["symbol"].nunique())
            if not ann_df.empty and "symbol" in ann_df.columns
            else "0"
        )
        status_table.add_row(
            "PSX Announcements", ann_file.name, str(n_ann), ann_span, f"{n_sym} symbols"
        )
    else:
        status_table.add_row("PSX Announcements", ann_file.name, "0", "N/A", "0 symbols")

    if signals_file.exists():
        sig_df = read_parquet(signals_file)
        n_sig = len(sig_df)
        sig_span = (
            f"{sig_df['published_at'].min()[:10]} -> {sig_df['published_at'].max()[:10]}"
            if not sig_df.empty and "published_at" in sig_df.columns
            else "N/A"
        )
        n_sig_sym = (
            str(sig_df["primary_symbol"].dropna().nunique())
            if not sig_df.empty and "primary_symbol" in sig_df.columns
            else "0"
        )
        status_table.add_row(
            "Processed News Signals",
            signals_file.name,
            str(n_sig),
            sig_span,
            f"{n_sig_sym} symbols",
        )
    else:
        status_table.add_row("Processed News Signals", signals_file.name, "0", "N/A", "0 symbols")

    if aligned_file.exists():
        al_df = read_parquet(aligned_file)
        n_al = len(al_df)
        al_span = (
            f"{al_df['session_target_date'].min()} -> {al_df['session_target_date'].max()}"
            if not al_df.empty and "session_target_date" in al_df.columns
            else "N/A"
        )
        n_al_sym = (
            str(al_df["primary_symbol"].dropna().nunique())
            if not al_df.empty and "primary_symbol" in al_df.columns
            else "0"
        )
        status_table.add_row(
            "Aligned News Signals",
            aligned_file.name,
            str(n_al),
            al_span,
            f"{n_al_sym} symbols",
        )
    else:
        status_table.add_row("Aligned News Signals", aligned_file.name, "0", "N/A", "0 symbols")

    if features_file.exists():
        feat_df = read_parquet(features_file)
        n_feat = len(feat_df)
        feat_span = (
            f"{feat_df['session_date'].min()} -> {feat_df['session_date'].max()}"
            if not feat_df.empty and "session_date" in feat_df.columns
            else "N/A"
        )
        n_feat_sym = (
            str(feat_df["symbol"].nunique())
            if not feat_df.empty and "symbol" in feat_df.columns
            else "0"
        )
        status_table.add_row(
            "Daily News Features",
            features_file.name,
            str(n_feat),
            feat_span,
            f"{n_feat_sym} symbols",
        )
    else:
        status_table.add_row("Daily News Features", features_file.name, "0", "N/A", "0 symbols")

    console.print()
    console.print(status_table)
    console.print()
