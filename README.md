# Pakistan Stock Exchange (PSX) Prediction Platform

[![Python 3.12](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/type%20checked-mypy-blue.svg)](http://mypy-lang.org/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-purple.svg)](LICENSE)

A research and forecasting tool for the 30 stocks of the KMI-30 (Shariah) index of the **Pakistan
Stock Exchange (PSX)**. It collects prices, news and economic figures, makes one forecast per stock
for the next session, checks every forecast afterwards, and shows all of it on a local dashboard.
Everything runs on your own computer, and all data stays there.

**What to expect from the forecasts.** In a test on 1 January 2025 to 24 December 2026 (14,674
forecasts, with the index members of each day), the model was right 56.4% of the time. Always
saying SELL was right 54.7% of the time. That lead is small and can still be luck (t-value 1.7).
The ten-day ranking did not beat trading costs, so it is shown only as an experiment. This is a
research tool, not investment advice.

---

## Table of Contents
1. [How it works](#how-it-works)
2. [Installation](#installation)
3. [Daily run on your computer](#daily-run-on-your-computer)
4. [Command reference](#command-reference)
5. [Dashboard](#dashboard)
6. [Stock Research (Google Antigravity)](#stock-research-google-antigravity)
7. [REST API](#rest-api)
8. [Tests and checks](#tests-and-checks)
9. [Project layout](#project-layout)

---

## How it works

```mermaid
flowchart TD
    subgraph Sources
        A1[SCS Trade, Yahoo Finance, PSX<br/>prices, splits, dividends]
        A2[Business Recorder, Dawn, PSX notices]
        A3[SBP rate, CPI, USD/PKR, Brent,<br/>KSE-100, KMI-30]
    end

    subgraph Features
        A1 --> C1[Technical indicators]
        A2 --> C2[News rules<br/>company, relevance, sentiment]
        A3 --> C3[Economic series<br/>by release date]
    end

    subgraph Forecast
        C1 & C2 & C3 --> C4[Combined table per stock and session]
        C4 --> D1[One shared XGBoost model<br/>for all stocks]
        D1 --> E1[(predictions.parquet)]
    end

    E1 --> F1[Audit against real closes]
    E1 --> F2[Paper trading]
    E1 --> F3[Dashboard :8501]
    E1 --> F4[REST API :8000]
```

- **One shared model.** One XGBoost model learns from all stocks together and forecasts the next
  session of each. It is trained again every week and saved. A stock with too little history falls
  back to a model of its own.
- **A fair track record.** Only the last forecast made before the open counts, once per stock and
  day. It is compared with always saying BUY and always saying SELL, whichever was better.
- **No look-ahead.** News, economic figures and research count only from the session on which they
  were known. All-stock tests use a stock only on days it was in the KMI-30.
- **PSX rules.** Daily price limits as they applied on each date (7.5% until May 2024, raised in
  steps to 10% by 22 July 2024, or Re 1 if larger), prices adjusted for splits, bonus shares and
  dividends, Friday sessions, PSX holidays, and 0.265% trading cost per side.
- **Local files.** Data is kept as Parquet files under `data/`, with DuckDB for queries.
- **Gentle on the sources.** Downloads from PSX run one at a time with pauses.

---

## Installation

You need Python 3.12 or newer and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/masimbutt001/PSX_Prediction.git
cd PSX_Prediction
uv sync --extra dev          # the program plus the test tools
uv run psx version
uv run psx config show
```

First load of the data (then let the daily run keep it up to date):
```bash
uv run psx data bootstrap                # five years of prices for every followed stock
uv run psx data corporate-actions        # splits, bonus shares and dividends
uv run psx news fetch
uv run psx news process
uv run psx macro update
uv run psx features build
uv run psx news align
uv run psx features merge
uv run psx model shared-train            # train and save the forecast model
```

The dashboard keeps `psx.exe` open on Windows. Stop it before you run `uv sync` again.

### Menu for Windows
Double-click `psx_menu.bat` in the project folder, type a number and press Enter. It opens and
stops the dashboard, runs the daily update, forecasts a stock, shows the ranking, paper trading
and the other everyday commands, and takes any other `psx` command as text. For an icon on the
desktop, right-click the file and choose Show more options > Send to > Desktop.

---

## Daily run on your computer

Git holds source code only: all data stays in the local `data/` folder, which is not committed.

### One-time setup on Windows 11 (Task Scheduler)
From the repository folder in PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_laptop_schedule_windows.ps1
```
This registers a "PSX Daily Pipeline" task that checks every hour and at log-on. Each check runs
`psx schedule run-daily --catch-up`, which does the work once per PSX trading day after market
close (17:00 PKT Mon-Thu, 18:00 PKT Fri, when the closing prices are published), skips holidays,
and retries a failed day up to three times. If the laptop was off, the missed run happens at the
next check, as long as the next session has not opened yet.
After each run Windows shows a notification with the new calls, or with what went wrong; a click
opens the dashboard. The same text is in `data\reports\daily_summary.txt`. Try it with
`uv run psx schedule test-alert`, or turn it off with `notify: false` in `config/settings.yaml`.
The log is `data\scheduler.log` (at most four files of 2 MB); each run is also recorded in
`data\pipeline.log`.
To remove the task, run the same script with `-Uninstall`.

On macOS the equivalent is `bash scripts/install_laptop_schedule_macos.sh` (launchd).

### What a run does

| Step | Name | What happens |
| :--- | :--- | :--- |
| 1 | `update_prices` | Gets today's closing prices of all followed stocks, and of stocks you own outside the list. |
| 2 | `collect_news` | Reads the news feeds, PSX notices, company results (sales, profit, earnings per share) and the dividend and meeting lists, then works out the company, relevance and tone by rules. |
| 3 | `update_macro` | Updates USD/PKR, Brent, the SBP rate, CPI, KSE-100 and KMI-30. |
| 4 | `build_features` | Calculates the indicators and the combined table per stock. |
| 5 | `generate_predictions` | Forecasts the next session of every stock and saves the ten-day ranking. |
| 6 | `audit_predictions` | Checks earlier forecasts against the real closes. |
| 7 | `paper_trading` | Notes what every paper account wants to hold at the next open. |
| 8 | `rank_stocks` | Saves the ranking of all followed stocks, and asks for new research where a result came out, where research is older than 60 days or where there is none. |
| 9 | `retrain_models` | Once a week: trains the shared model again and saves it. |

A run stops at the first failed step unless you pass `--continue-on-error`. Every run is added to
`data/pipeline.log` (one JSON line each).

---

## Command reference

`uv run psx --help` lists all commands, and `--help` after any command lists its options.

### Settings and storage
```bash
uv run psx config show                   # settings and the followed stocks
uv run psx storage init                  # create the data folders
uv run psx storage status
```

### Prices (`psx data`)
```bash
uv run psx data bootstrap --symbols OGDC,MEBL,LUCK --years 3
uv run psx data update                   # newest sessions of every stock
uv run psx data update --symbols SYS,ENGROH
uv run psx data audit                    # missing sessions and odd values

# Split, bonus and dividend history (Yahoo Finance) so prices are adjusted.
# Saved under data/processed/corporate_actions/; the daily run refreshes it weekly.
# Add stocks Yahoo lacks by hand in config/corporate_actions.yaml.
uv run psx data corporate-actions
uv run psx data corporate-actions --show

# Every KMI-30 list since November 2021 and the prices of stocks that left the index.
# All-stock tests then use each stock only while it was in KMI-30. The first run asks PSX
# for about 100 small files, 10 seconds apart; after that the daily run reads one a week.
uv run psx data kmi30
uv run psx data kmi30 --show
```

### News (`psx news`)
```bash
uv run psx news fetch                    # Business Recorder, Dawn and PSX notices
uv run psx news fetch --source dps --count 50
uv run psx news process                  # company, relevance, good or bad
uv run psx news align                    # daily news figures per stock
uv run psx news status
```

### Economic figures (`psx macro`)
```bash
uv run psx macro update
uv run psx macro status
```

SBP policy rates and PBS CPI releases are read from `config/macro_rates.yaml`. Add a line there
whenever SBP announces a decision or PBS publishes CPI. 6-month KIBOR is currently estimated as
the policy rate plus the spread set in that file. USD/PKR and Brent come from Yahoo
Finance; if Yahoo fails, the previously saved values are kept and the macro step is reported as
failed (no synthetic data is generated). KSE-100 and KMI-30 closes come from SCS Trade (full
history since November 2021 on the first run). Days before a series starts stay empty.

### Features and models (`psx features`, `psx model`)
```bash
uv run psx features build                # technical indicators
uv run psx features merge                # indicators, news and economic figures in one table

uv run psx model shared-train            # train the live model on all history and save it
# The test behind the numbers at the top: quarter by quarter, past members, trading costs
uv run psx model shared-test --start 2025-01-01 --end 2026-12-24

# Studies on one stock. Families: all, baselines, logistic, random_forest, xgboost,
# trees, ensemble, stacking
uv run psx model train --symbol MEBL --model-type xgboost
uv run psx model compare --symbol OGDC
uv run psx model ablation --symbol OGDC  # do news and economic figures help?
```

### Forecasts (`psx predict`)
```bash
uv run psx predict --symbol OGDC         # forecast the next session and save it
uv run psx predict audit                 # check past forecasts against real closes
uv run psx predict audit --symbol OGDC
```

### Trading rules on past prices (`psx backtest`)
```bash
# Swing strategy on every stock, with an early and a later period
uv run psx backtest --strategy swing --all --oos-from 2025-06-01

# Every rule (MA crossover, MACD, Awesome Oscillator saucer, Heikin-Ashi, Parabolic SAR,
# Bollinger W-bottom, RSI head-and-shoulders, hammer reversal, Dual Thrust, 1-day
# momentum) and the swing strategy against buy and hold
uv run psx backtest --strategy compare --all
uv run psx backtest --strategy psar --all
```

### Paper trading (`psx paper`)
```bash
uv run psx paper show                    # results of each account so far
uv run psx paper update                  # note what each account wants before the next open
```

### Results and dividend calendar (`psx calendar`)
```bash
uv run psx calendar show                 # coming dividends and meetings, newest results
uv run psx calendar update               # read the dividend, meeting and results lists again
```

### Studies (`psx quant`, `psx smartmoney`, `psx flows`)
Reports are saved in `data/reports/`.
```bash
uv run psx quant risk --all --check      # Monte Carlo 1-month VaR, risk range, vol regime
uv run psx quant pairs --backtest        # KMI-30 cointegrated pairs and a long-only pair rule
uv run psx quant oil                     # Brent and USD/PKR against OGDC, PPL, MARI
uv run psx quant results-move            # expected move around results notices
uv run psx quant portfolio               # KMI-30 weights: min-variance, risk parity, ...

uv run psx smartmoney scan --all         # accumulation and distribution score per stock
uv run psx smartmoney backtest --all     # did a high score lead to better returns?

uv run psx flows update                  # futures rows from the PSX daily files (slow on purpose)
uv run psx flows futures                 # futures positioning per stock
uv run psx flows insiders                # insider filings and buy-backs
uv run psx flows backtest
uv run psx flows model-test              # would these readings improve the model?
```

### Daily run (`psx schedule`)
```bash
uv run psx schedule status               # times, last runs
uv run psx schedule run-daily            # run all steps now
uv run psx schedule run-daily --dry-run
uv run psx schedule run-daily --step generate_predictions --step paper_trading
uv run psx schedule run-daily --symbols OGDC,MEBL --continue-on-error
uv run psx schedule run-daily --catch-up # what the Windows task runs every hour
uv run psx schedule test-alert           # show the notification now
uv run psx schedule start                # stay open and run at the set times instead
```

### Health (`psx health`)
```bash
uv run psx health check                  # data feeds, forecast quality and drift
uv run psx health check --symbols OGDC,MEBL,SYS --detailed
uv run psx health drift --symbol OGDC --recent-sessions 60 --reference-sessions 250
```

---

## Dashboard

The dashboard is a Streamlit app with top navigation, a dark and a light theme, and interactive Plotly charts.

Run it from the repository root, so Streamlit picks up the theme in `.streamlit/config.toml` and the app finds `data/`:
```bash
uv run psx dashboard
# Alternatively:
uv run streamlit run src/psx_predictor/dashboard/app.py
```
Open your browser at `http://localhost:8501`. Switch between light and dark from the app menu: ⋮ > Settings > Theme.

### Pages

```
src/psx_predictor/dashboard/
├── app.py              -> Top navigation, stock search, data freshness, refresh
├── views/overview.py   -> KPIs (KSE-100, signals, hit rate, Brier, USD/PKR), watchlist with
│                          sector and signal filters, 30-session trend, CSV export,
│                          sector moves, last daily run, latest news
├── views/stock.py      -> Stock switcher, candlestick chart (1M-All, SMA 20/50, Bollinger,
│                          volume, next-session marker), prediction card with drivers,
│                          prediction history, risk (Monte Carlo cone, VaR, volatility
│                          gauge, expected move around results), results and
│                          dividends, news and research tabs
├── views/ranking.py    -> All followed stocks rated by the same rules, how earlier ratings did
│                          against the KSE-100, stocks close to a Shariah limit
├── views/portfolio.py  -> My portfolio: the shares you own, profit, dividends, risk, forecasts
│                          (saved only in data/portfolio/ on this computer)
├── views/calendar.py   -> Coming dividends and meetings, newest results against a year before,
│                          newest payouts
├── views/performance.py-> Live track record (hit rate, Brier, calibration chart, per stock)
│                          and the strategy backtester
├── views/paper.py      -> Paper trading: every strategy with pretend money, decided before
│                          each open and filled at real prices, against holding all stocks
├── views/quant.py      -> Quant lab: KMI-30 pairs scanner with the long-only pair rule, and
│                          the Oil Money study (Brent, USD/PKR and the E&P stocks), and
│                          the portfolio builder (weights, rebalanced backtest, network)
├── views/research.py   -> Stock research files, score history, catalysts, risks, sources
├── views/requests.py   -> Request deep research or a research video, with the request queue
└── views/pipeline.py   -> Daily run steps and errors, run history, price freshness per stock
```

---

## Stock Research (Google Antigravity)

Research is written by an AI agent, not by this app. Paste the prompt in
[`docs/research/antigravity_research_prompt.md`](docs/research/antigravity_research_prompt.md)
into Google Antigravity with this folder open. For each stock it writes
`data/research/<SYMBOL>_<YYYY-MM-DD>.json` (strict schema, version 1.1) and a matching `.md`
report. `data/research/` is gitignored and stays on your machine.

```bash
uv run psx research list                 # all research files with key scores
uv run psx research validate             # schema and PSX check; exit code 1 if a file is invalid
uv run psx research show --symbol OGDC   # latest research summary
uv run psx research rank                 # all followed stocks by the same rules, with fair values
uv run psx research due                  # which stocks need new research, and why
uv run psx research fix-links            # real pages behind temporary Google links in the sources
```

The Research page puts official numbers beside each file:
- **Numbers from PSX:** earnings of the last twelve months for the group and for the company alone,
  dividends and yield. A research number is labelled with the accounts it fits, and `validate`
  warns when it fits neither, when P/E or upside do not add up, or when a fair value was copied
  from the file before.
- **Fair value:** low, middle and high from the program's own calculation (its own usual price, the
  other followed stocks, and its book value against the SBP rate). Broker targets are not used.
- **Shariah:** the screening ratios of the newest PSX notice against their limits, kept in
  `config/shariah_screen.yaml`. The dashboard warns when that list is older than seven months.
- **Cash and debt:** cash earned per rupee of profit, debt and overdue energy bills, from the
  research file or from `data/research/accounts/<SYMBOL>.json`.

**Ranking.** The Ranking page rates all followed stocks against each other by fixed rules: value,
quality, growth and momentum count the same. BUY is one of the best eight that earns money and
costs less than its middle fair value, SELL one of the weakest eight that does not. Where earnings
swing a lot, as at refineries, the price must be outside the whole fair value range. A simpler version
(earnings yield, yearly growth, momentum) was tested on 2023 to 2026 prices of 25 stocks and showed
no advantage: over the next three months the best six did 1.7 points worse than the weakest six,
which is within chance. So it puts facts in order and is not a
forecast. The daily run saves each ranking in `data/processed/companies/ratings.parquet` and never
changes it, and the page follows these ratings and those of the research files against the KSE-100
after one, three and six months.

Animated, narrated videos (broker research note style, natural voice) can be made from each report with
[`docs/research/antigravity_video_prompt.md`](docs/research/antigravity_video_prompt.md). They are
saved to `data/research/videos/` (also gitignored), with an `index.json` listing every video.

### Requesting research or a video

The dashboard's **Requests** page queues a deep research or research video request for one or more
stocks. Each request is saved to `data/research/requests/<id>.json` with the filled-in prompt next
to it (`<id>.prompt.md`), ready to run in Antigravity or to hand to Claude. A request closes on its
own once the research file (or a video newer than the request) appears.

The daily run adds a research request on its own when a company publishes a result, when the newest
research is older than 60 days, and when a stock has none. A request you cancel is not made again
for the same reason.

```bash
uv run psx research requests                   # open requests (--all for done and cancelled)
uv run psx research request video OGDC,PPL     # queue from the command line (--note, --language)
uv run psx research request-prompt <id>        # print the ready-to-run prompt
uv run psx research request-status <id> done   # pending | in_progress | done | cancelled
```

How research is used:
- The Stock page and the Research page show it next to the forecast, and every forecast stores the
  research it was made with (`research_json`).
- `psx features merge` adds `research_*` columns (sentiment, outlook, stance, fundamentals,
  valuation, risk, upside, days to next event). A session only sees research dated on or before
  it. The influence halves every 30 days and stops after 120 days.
- The shared model does not use these columns yet, because there is not enough research history to
  learn from. The one-stock models of `psx model train` do see them.

---

## REST API

```bash
uv run psx api start                     # http://127.0.0.1:8000, documentation at /docs
uv run psx api start --port 8080 --reload
uv run psx api start --dry-run
```

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, time and version. |
| `GET` | `/stocks` | The followed stocks (`?sector=`, `?enabled_only=true`). |
| `GET` | `/stocks/{symbol}` | One stock and whether its data is there. |
| `GET` | `/stocks/{symbol}/history` | Daily prices (`?days=100`). |
| `GET` | `/stocks/{symbol}/latest-prediction` | The newest forecast, made now if none is saved. |
| `GET` | `/predictions` | Saved forecasts, one per stock and day (`?symbol=`, `?unresolved_only=`, `?limit=`, `?all_records=true`). |
| `GET` | `/backtests/{symbol}` | A simple rule on past prices (`?strategy=sma_crossover`, `buy_and_hold` or `momentum`). |

```bash
curl "http://127.0.0.1:8000/backtests/OGDC?strategy=momentum&initial_cash=1000000"
```

---

## Tests and checks

The tests need no internet and never contact PSX.

```bash
uv run pytest
uv run ruff check .
uv run mypy src
```

`tests/unit/test_readme.py` checks that every command, option and API address in this file exists.

---

## Project layout

```
PSX_Prediction/
├── config/                 # Settings kept in git
│   ├── settings.yaml       # Folders, time zone, notification
│   ├── stocks.yaml         # The followed stocks (KMI-30)
│   ├── macro_rates.yaml    # SBP policy rate decisions and CPI releases
│   ├── shariah_screen.yaml # Shariah screening ratios from the newest PSX notice
│   ├── market_holidays.yaml
│   └── corporate_actions.yaml
├── data/                   # Your data, never committed
│   ├── raw/                # As downloaded
│   ├── processed/          # Prices, news, economic series, index lists, futures rows
│   ├── features/           # Indicators and combined tables
│   ├── predictions/        # Every forecast ever made, and the ten-day ranking
│   ├── models/             # The saved shared model
│   ├── paper/  portfolio/  # Paper accounts and the shares you own
│   ├── reports/            # Study results and the daily summary
│   ├── research/           # Research files, requests and videos
│   └── pipeline.log        # One line per run
├── docs/                   # Design notes and the original phase specifications
├── psx_menu.bat            # Menu of the everyday commands for Windows
├── scripts/                # Install the daily run on Windows or macOS
├── src/psx_predictor/
│   ├── api/                # REST API
│   ├── backtesting/        # Trading rules, simulator, past index members
│   ├── cli/                # The psx command, one module per command group
│   ├── collectors/         # Prices and index lists: SCS Trade, Yahoo Finance, PSX
│   ├── companies/          # Company results, dividends and coming events
│   ├── config/             # Reads config/
│   ├── dashboard/          # Streamlit app
│   ├── features/           # Indicators and the combined table
│   ├── flows/              # Futures positioning and insider filings
│   ├── macro/              # Economic series and index levels
│   ├── models/             # Shared model, one-stock models, tests
│   ├── monitoring/         # Data checks, forecast quality, drift
│   ├── news/               # Feeds, PSX notices, headline rules
│   ├── paper/              # Paper trading
│   ├── portfolio/          # The shares you own
│   ├── predictions/        # Live forecasts, registry, track record
│   ├── processing/         # Price updates, splits and dividends
│   ├── quant/              # Risk, pairs, oil, results moves, smart money
│   ├── research/           # Research files and requests
│   ├── scheduler/          # Daily run and its notification
│   ├── storage/            # Parquet files and DuckDB
│   └── price_limits.py     # PSX price limits by date
└── tests/
```

---

## License

Apache License 2.0, see [LICENSE](LICENSE).
