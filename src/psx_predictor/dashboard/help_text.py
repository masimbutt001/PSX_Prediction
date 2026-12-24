"""Plain-language explanations behind the (?) buttons on every dashboard page.

Each topic says what the element is, what it tells you and how to read it. The text is
written from the code that fills the element, so keep it in step when that code changes.
`speech_text` turns a topic into the text the Listen button reads aloud.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class HelpTopic:
    title: str
    body: str  # Markdown: short paragraphs and "- " bullets, **bold** allowed


def _t(title: str, body: str) -> HelpTopic:
    lines = [ln.strip() for ln in body.strip().splitlines()]
    return HelpTopic(title=title, body="\n".join(lines))


HELP: dict[str, HelpTopic] = {
    # ------------------------------------------------------------------ header
    "hdr_freshness": _t(
        "Data freshness",
        """
        **What it is:** a status line that shows the newest trading day in your price files.

        **How to read it:**
        - A **green dot** and "all up to date" means every stock has prices for the newest
          session.
        - An **amber dot** lists the stocks that are behind. Their signals are based on older
          prices.
        - A **red dot** means there is no price data yet.

        **What to do:** use **Refresh** after a job finishes outside the dashboard, so the
        pages read the files again. To fetch missing days, use **Update prices** on the
        Pipeline page.
        """,
    ),
    # ------------------------------------------------------------ my portfolio
    "my_value": _t(
        "Portfolio value",
        """
        **What it is:** the number of shares you entered times the last closing price, added up
        over all your stocks.

        **How to read it:** the line below shows how much the value moved on the last trading
        day. Prices are closing prices from the daily run, not live prices.
        """,
    ),
    "my_profit": _t(
        "Profit or loss",
        """
        **What it is:** today's value minus what you paid for the shares you still own.

        **What is not in it:** dividends are shown on their own card. Broker fees and taxes are
        not included, and neither are shares you already sold.
        """,
    ),
    "my_dividends": _t(
        "Dividends",
        """
        **What it is:** cash dividends since you bought each stock, before tax. It is counted
        only for rows with a purchase date, because the page must know which dividends you were
        there for.

        **Where it comes from:** the saved dividend history, refreshed about once a week. A new
        dividend can take a few days to show up.
        """,
    ),
    "my_bad_month": _t(
        "Bad month",
        """
        **What it is:** a loss your shares could reach or pass in about 1 month out of 20. It
        comes from thousands of simulated months, built from how your mix of stocks moved on
        real days in the last year.

        **How to read it:** ask yourself if you could live with this loss. If not, the mix is
        too risky for you.

        **Limits:** a crash can be worse than anything in the last year.
        """,
    ),
    "cal_coming": _t(
        "Coming dividends and meetings",
        """
        **What it is:** everything listed for your stocks in the next 60 days. The list comes
        from SCS Trade and is read again on every daily run.

        - **Dividend, bonus or right issue:** the date is the first day on which a buyer no
          longer gets it. The details name the last day to buy with it.
        - **Board meets on the results:** the company will publish its profit on that day. Prices
          often move more than usual around it.
        - **Shareholders' meeting:** usually only votes and formalities.

        A meeting that is moved or called off disappears from the list after the next daily run.
        """,
    ),
    "cal_results": _t(
        "Newest results",
        """
        **What it is:** the last quarter or year each company has reported, with the largest
        improvement first.

        **How to read it:** the change compares the earnings per share with the same period one
        year before. From three times as much on, it says how many times. When one of the two
        periods was a loss there is no fair percentage, so it says that in words.

        **Company or group:** a company that owns others, such as HUBC or LUCK, publishes two
        results: one for itself and one for the whole group. The table uses the group where PSX
        lists it, because shareholders own a part of the whole group. "—" means the group's
        number of a year before is not known yet, so there is no fair comparison. The sales
        column is always the company's own.

        **Careful:** the market often expects a result already. A good number does not mean that
        the price will rise, and this table is not used by the forecast.
        """,
    ),
    "cal_payouts": _t(
        "Newest payouts",
        """
        **What it is:** dividends, bonus shares and right issues that have already started, newest
        first.

        **How to read it:** companies announce a payout in percent of the face value of the
        share, not of its price. Where the face value is known, the amount in rupees is shown.
        The last column divides the dividend by the share price on the day before. Taxes are not
        taken off.
        """,
    ),
    "my_table": _t(
        "Your stocks",
        """
        **What it is:** one row for each stock you own.

        - **Part of money** is how much of your total value sits in that stock.
        - **Part of risk** is how much of the ups and downs come from it. When it is much larger
          than its part of the money, that stock makes your portfolio swing.
        - **Forecast** is the model's call for the next session, the same as on the Overview.
          It is a forecast about one day, not advice to buy or sell your shares.

        **What to do:** click a row to open that stock.
        """,
    ),
    "my_checks": _t(
        "Things to check",
        """
        **What it is:** points about your shares that are easy to miss: a coming dividend or
        meeting, one stock or one sector that is very large, a stock that is no longer in the
        KMI-30 list, an old price, or bonus shares that arrived after you entered your numbers.

        **What to do:** read them and decide for yourself. Nothing is changed for you.
        """,
    ),
    "my_edit": _t(
        "Enter your shares",
        """
        **What it is:** the list of shares you own. Use one row for each purchase, or one row
        for each stock with your average price.

        **How to use it:** choose the stock, type the number of shares you own today and the
        price you paid for one share. The purchase date is optional and is needed only for
        dividends. Press **Save** when you are done.

        **Privacy:** the list is saved only on this computer, in the portfolio folder of your
        data. It is never uploaded.
        """,
    ),
    # ------------------------------------------------------------ paper trading
    "pt_result": _t(
        "Paper accounts",
        """
        **What it is:** each strategy manages one million rupees of pretend money, starting on
        the same day. Every evening it notes which stocks it wants, before the next session is
        known. The orders then fill at the real opening price, with the usual trading costs.

        **How to read it:** look at **Lead**, which compares each account with simply holding
        all KMI-30 stocks. In a falling market an account that keeps most of its money in cash
        looks good without any skill, so also look at **Invested**.

        **So far** says if a result means something yet. It stays at "too early to tell" for the
        first 60 trading days.

        **Why it matters:** a backtest can look good because the rules were picked on the same
        past. Here nobody knows the result in advance.
        """,
    ),
    "pt_chart": _t(
        "Value over time",
        """
        **What it is:** the value of the chosen accounts after each trading day. All of them
        start at one million rupees. The KMI-30 index is scaled to the same start.

        **How to read it:** a line above "Hold all KMI-30 stocks" means that rule has done
        better than doing nothing, after costs.
        """,
    ),
    "pt_holdings": _t(
        "What the account owns",
        """
        **What it is:** the stocks in the chosen account now, and the changes it wants to make
        when the market opens next.

        **How it buys:** each stock gets an equal part of the account, one part for each stock
        in the list. The ten-day account splits its money over its five picks. The rest waits
        in cash. An order does not fill when a stock is locked at
        its daily limit; it is tried again the next day.
        """,
    ),
    "pt_trades": _t(
        "Latest paper trades",
        """
        **What it is:** the newest buys and sells of the chosen account, at the opening price of
        that day. **Profit** is shown for sales, after the costs of buying and selling.

        **How to read it:** many trades mean high costs. Buying and selling once costs about
        half a percent of the money used.
        """,
    ),
    # ---------------------------------------------------------------- overview
    "ov_kse100": _t(
        "KSE-100",
        """
        **What it is:** the main index of the Pakistan Stock Exchange, made of the 100
        biggest companies. It is read from SCS Trade during the daily run.

        **What it tells you:** the big number is the index level at the last close. The line
        below is how much it moved that day.

        **How to read it:** green with an up arrow means the market as a whole rose, red with
        a down arrow means it fell. Use it as background: when the whole market falls, most
        single stocks fall with it.
        """,
    ),
    "ov_signals": _t(
        "Signals",
        """
        **What it is:** a count of today's model signals across all tracked stocks, in the
        order **BUY · HOLD · SELL**. For example "5 · 18 · 7" means 5 BUY, 18 HOLD and 7 SELL.

        **Where the signals come from:** for each stock the model estimates the chance that
        the next session closes **higher** than the last close.
        - **BUY** when that chance is **52% or more**.
        - **SELL** when it is **48% or less**.
        - **HOLD** when it is in between, which means the model has no clear view.

        **How to read it:** it gives the mood of the model for the next session. Many BUYs
        means it leans up on most stocks. A 52% chance is only slightly better than a coin
        flip, so treat a single signal as a weak hint, not a decision. Check the Performance
        page to see how often signals have been right.
        """,
    ),
    "ov_hit_rate": _t(
        "Hit rate",
        """
        **What it is:** the share of past BUY and SELL calls that turned out right. A **BUY**
        is right if the stock closed higher, a **SELL** if it closed flat or lower.

        **What counts:** one call per stock per market day, and only if it was made before
        that market day opened. Re-runs and late calls are left out.

        **How to read it:** compare it with the simple rule written under it. That rule always
        makes the same call. When prices mostly fall, always saying SELL is right most of the
        time without knowing anything, so the model only adds something when its number is
        higher (green). Red means the simple rule did as well or better.
        """,
    ),
    "ov_brier": _t(
        "Brier score",
        """
        **What it is:** a score for how good the model's percentages are, not just its
        direction. For each prediction it takes the gap between the stated chance of UP and
        what happened (1 if the stock rose, 0 if not), squares it, and averages them all.

        **How to read it:** **lower is better**, and 0 would be perfect. The number under it
        is what you would score by stating the same average chance for every stock every day.
        Below that number (green) the percentages carry some real information. Above it (red)
        they do not.
        """,
    ),
    "ov_usdpkr": _t(
        "USD / PKR",
        """
        **What it is:** how many Pakistani rupees one US dollar costs, from the daily macro
        update.

        **How to read it:** a rising number means the rupee got **weaker**. That is shown
        red, because a weaker rupee usually hurts importers and the market mood. A falling
        number means the rupee got stronger and is shown green. Exporters and companies with
        dollar income can gain from a weaker rupee.
        """,
    ),
    "ov_watchlist": _t(
        "Watchlist and signals",
        """
        **What it is:** one row for every stock you track, with its latest price, recent
        moves and the model's signal for the next session.

        **The columns:**
        - **Close (PKR):** last closing price.
        - **1D % and 5D %:** change over the last session and the last 5 sessions.
        - **30 sessions:** a tiny line of the last 30 closes, to see the trend at a glance.
        - **Signal:** BUY, HOLD or SELL for the next session.
        - **Chance of UP:** the model's probability that the next close is higher.
        - **Smart money:** the accumulation (plus) or distribution (minus) score from
          -100 to +100, and its reading. Coloured when it is beyond 15 either way.
        - **Indicators:** how many of the Chart signals on the Stock page read bullish and
          bearish on the latest session (Heikin-Ashi, Parabolic SAR, Awesome Oscillator
          and the candlestick and chart patterns).
        - **Research:** the stance from your newest research file, if there is one.

        **Only the Signal comes from the model.** The smart money and indicator columns are
        shown beside it, not fed into it, because none of them has shown a lasting edge in
        testing. Read them as a second opinion: a BUY with accumulation and mostly bullish
        indicators has more behind it than one without.

        **How to use it:** filter by signal with the buttons on the right and by sector with
        the chips. Filters combine. Click a row to open that stock. **Export CSV** saves the
        full list as a spreadsheet file.
        """,
    ),
    "ov_sectors": _t(
        "Sector moves, last session",
        """
        **What it is:** the average one-day price change of the tracked stocks in each
        sector, for the last session.

        **How to read it:** green bars to the right rose, red bars to the left fell. The
        longest bars are the sectors that moved most. A sector average can come from only one
        or two stocks, so a big bar may just be one company's news. Hover a bar for the exact
        number.
        """,
    ),
    "ov_last_run": _t(
        "Last daily run",
        """
        **What it is:** the result of the most recent automatic daily update. It runs six
        steps in order: prices, news and announcements, macro data, features, predictions,
        and the audit that scores past predictions.

        **How to read it:** each step shows a green tick when it worked, a grey dash when it
        was skipped and a red mark when it failed. The line on top says when it ran and how
        long it took. If a step failed, the signals may be based on old data.

        **What to do:** **Run now** starts the full update in the background on this
        computer. **Open pipeline details** shows the error and lets you rerun one step.
        """,
    ),
    "ov_smart_money": _t(
        "Smart money, latest session",
        """
        **What it is:** the KMI-30 stocks with the strongest accumulation and distribution
        readings on the latest session, from the smart money score on each Stock page.

        **How to read it:** a high score means heavy-volume days closed strong and more
        volume traded on up days. A low score means the opposite. It shows footprints in
        the daily bars, not who traded, so open the stock and check the reasons. The daily
        run also saves the full list to the reports folder.
        """,
    ),
    "ov_calendar": _t(
        "Coming up",
        """
        **What it is:** the next five dividends and meetings of the stocks you follow or own.

        **How to read it:** the date of a dividend is the first day on which a buyer no longer
        gets it. To receive the dividend you must have bought by the day named below it. The
        share price usually opens lower on that date by about the size of the dividend.

        The Calendar page shows all of them, with the newest results and payouts.
        """,
    ),
    "ov_news": _t(
        "Latest news",
        """
        **What it is:** the five newest headlines that matter here: news about a stock you
        follow, about the PSX, or about Pakistan's economy, from Business Recorder, Dawn and
        PSX notices. Foreign markets, sport, politics and routine notices are left out.

        **How to read it:** each headline has a tag. **POS** means it reads as good news,
        **NEG** as bad news and **NEU** as neutral. The tag comes from rules about the words in
        the headline, not from reading the article, so it can miss context. Under each headline
        you see the source, the stock it is about (or "Market") and the date.
        """,
    ),
    # ------------------------------------------------------------------ stocks
    "sd_title": _t(
        "Price and actions",
        """
        **What it is:** the stock's name, sector and last closing price, with the change from
        the session before.

        **The buttons:**
        - **Refresh prediction:** retrains the model on this stock's history now and logs a
          new prediction for the next session.
        - **Prices CSV:** saves all price history for this stock as a spreadsheet file.
        - **Update prices:** fetches the newest sessions for this stock in the background.
        """,
    ),
    "sd_chart": _t(
        "Price chart",
        """
        **What it is:** a candlestick chart of the daily prices. Each candle is one session:
        the box runs from the open to the close, and the thin line shows the high and low.
        A green candle closed higher than it opened, a red one closed lower.

        **The options:**
        - **1M to All:** how much history to show.
        - **SMA 20 / SMA 50:** the average close of the last 20 or 50 sessions. Price above a
          rising average suggests an uptrend.
        - **Bollinger:** a band two standard deviations around SMA 20. Price near the top band
          is stretched up, near the bottom band stretched down.
        - **Volume:** shares traded each day, in the lower panel.
        - **Heikin-Ashi:** swaps the candles for "average" candles that smooth out the noise.
          Long runs of one colour show a steady trend; a change of colour hints at a turn.
        - **Parabolic SAR:** dots under the price in an uptrend and over it in a downtrend.
          When the price crosses the dots, the trend has flipped. Traders use them as a
          trailing stop.
        - **Patterns:** markers where a candle or chart pattern appeared. Green triangles
          under a candle are bullish (hammer, inverted hammer, RSI inverse head and
          shoulders), red triangles over a candle are bearish (shooting star, hanging man,
          RSI head and shoulders), and a green star marks a Bollinger W-bottom breakout.

        **The marker after the last candle** is the next-session forecast: a triangle up or
        down with the chance of UP.

        Drag to zoom into a period, double-click to zoom back out.
        """,
    ),
    "sd_smart_money": _t(
        "Smart money",
        """
        **What it is:** a score from -100 to +100 that reads the footprints big buyers and
        sellers leave in daily price and volume. Above +15 reads as accumulation, below -15
        as distribution, and beyond 40 either way as strong.

        **What goes into it:**
        - **Money flow (Chaikin, 20 sessions):** whether the stock closes near the high or
          the low of the day, weighted by volume. Big buyers tend to push closes up.
        - **Volume flow (OBV, 20 sessions):** whether more shares traded on up days or on
          down days.
        - **Heavy days (last 10 sessions):** days with at least twice the usual volume that
          closed strong or weak, breakouts to a 20-day high or low on that volume, and
          absorption (heavy volume but the price barely moved).
        - **Divergence:** the price fell over 20 sessions while volume kept flowing in
          (bullish), or rose while volume flowed out (bearish).

        **How to read it:** it is a clue to check, not proof. It cannot see who traded, and
        on PSX pumps and retail rushes also make heavy volume. The Smart money test in the
        Quant lab shows how later returns followed each reading.
        """,
    ),
    "sd_smart_money_chart": _t(
        "Smart money footprints chart",
        """
        **Top:** the price, with green triangles on heavy-volume up days that closed near
        the high, red triangles on heavy-volume down days that closed near the low, amber
        diamonds on absorption days and open circles where a divergence started.

        **Middle:** the daily score. Dotted lines mark the accumulation and distribution
        levels.

        **Bottom:** the Accumulation/Distribution line and On-Balance Volume. When they climb
        while the price goes sideways or down, buying is running ahead of the price. When
        they fall while the price rises, the rally has less volume behind it.
        """,
    ),
    "sd_futures": _t(
        "Futures positioning",
        """
        **What it is:** how much of the stock's trading happens in its deliverable futures
        contract, and what futures buyers pay over the ready price. It is read from the
        daily market summary file PSX publishes after each session.

        **How to read it:**
        - **Futures share of volume:** futures volume over futures plus ready volume. A
          jump to well above its usual level means traders are using leverage.
        - **Basis:** the most active contract's close over the ready close. Buyers paying
          up push it above its usual level; heavy futures selling pushes it below.
        - **Leveraged buying:** futures share at least one and a half times usual, the basis
          at least one standard deviation above its 20-session norm, on an up day.
          **Leveraged selling** is the mirror image.

        PSX publishes no open interest, so it cannot show whether positions are being
        opened or closed. Only stocks with a futures contract have this view.
        """,
    ),
    "sd_insiders": _t(
        "Insider filings and buy-backs",
        """
        **What it is:** the PSX notices a company files when its directors, CEO, executives
        or substantial shareholders deal in its shares, and its own share buy-back notices.

        **How to read it:** a filing tells you an insider dealt on that date. The form itself
        is a scanned document, so open it to see who it was, whether they bought or sold and
        how many shares. Insider buying is one of the clearest signs that people close to
        the company think the price is too low. A buy-back means the company itself is
        buying.

        The list only goes back to when the daily run started saving announcements.
        """,
    ),
    "sd_signals": _t(
        "Chart signals",
        """
        **What it is:** what each chart pattern and indicator says on the latest session.

        - **Heikin-Ashi trend:** how many smoothed candles in a row rose or fell.
        - **Parabolic SAR:** whether the stop-and-reverse dots sit under the price
          (uptrend) or over it (downtrend).
        - **Awesome Oscillator:** short-term momentum (5 sessions) against longer-term
          momentum (34 sessions). Above zero is bullish. A "saucer" is a short dip in
          momentum that turns back up while it is still above zero.
        - **Bollinger squeeze:** the bands are unusually narrow. Quiet markets often come
          before a big move, but the squeeze does not say which way.
        - **Hammer, inverted hammer, hanging man, shooting star:** one-candle reversal
          shapes with a small body and one long shadow. Whether they are bullish or bearish
          depends on the trend before them.
        - **Bollinger W-bottom:** a double bottom where the second low holds inside the
          lower band, confirmed when the price breaks above the high between the two lows.
        - **RSI head-and-shoulders:** the classic three-peak top drawn on the RSI line
          instead of the price, confirmed when RSI falls through the low between the
          shoulders. The inverse version is bullish.

        **How to read it:** these describe the chart. On their own they are not proven to
        predict PSX prices; the backtests in later phases test each one against buy and
        hold.
        """,
    ),
    "sd_stats": _t(
        "Key numbers",
        """
        - **52-week high and low:** the highest and lowest price over the last 252 sessions,
          about one year.
        - **Daily volatility, 20d:** how much the price typically moves in a day, measured
          over the last 20 sessions. 2% means a normal day moves about 2% up or down.
        - **Avg volume, 20d:** the average number of shares traded per day, in millions.
        - **1-year change:** the price change over the last 252 sessions.
        - **Sessions on file:** how many trading days of history are stored. More history
          gives the model more to learn from.
        """,
    ),
    "sd_next_session": _t(
        "Next session prediction",
        """
        **What it is:** the model's latest forecast for the next trading session, and the
        signal it gives.

        **How to read it:**
        - The **ring** shows the chance the next close is higher than the last one. 50% means
          no idea. The ring turns green at 55% or more and red at 45% or less.
        - The **chip** is the signal: BUY at 52% or more, SELL at 48% or less, HOLD in between.
        - **Confidence** is how far the chance is from 50%, scaled to 0 to 100%. A 60% chance
          gives 20% confidence, a 50% chance gives 0%.
        - **Model** is the method used. "Shared XGBoost" learns from all KMI-30 stocks
          together and is trained again every week. "XGBoost" is the older method, one model
          for each stock.
        - **Research** is the stance from your newest research file, if any.
        - **Hit rate, 60 sessions** is how many of this stock's BUY and SELL calls were right
          over its last 60 scored sessions, next to the rule of always making the same call.

        If research disagrees with the model's direction, a warning appears below.
        """,
    ),
    "sd_drivers": _t(
        "Why the model thinks this",
        """
        **What it is:** the five inputs that moved this forecast most, such as recent moves,
        RSI or volume.

        **How to read it:** a green bar to the right pushed the chance of UP higher for this
        stock today. A red bar to the left pushed it lower. A longer bar had more effect.

        **Older forecasts** from the "XGBoost" model show only green bars. There a longer bar
        means the model used that input more, not that it pushed the price up.
        """,
    ),
    "sd_ten_day": _t(
        "Next ten sessions",
        """
        **What it is:** an experiment. Every evening the model ranks the KMI-30 stocks by their
        chance to do better than the middle stock over the next ten sessions.

        **Why it is not a signal:** in the test on 2025 and 2026 the ranking pointed slightly in
        the right direction, but the five best stocks did not beat the others after trading
        costs.

        **What happens with it:** the account "Ten-day picks" on the Paper trading page follows
        it with pretend money. If it starts to work, you will see it there.
        """,
    ),
    "sd_history": _t(
        "Prediction history",
        """
        **What it is:** the last 40 predictions for this stock, newest first.

        **The columns:** the **session** predicted, the **signal**, the **chance of UP** the
        model gave, the **actual move** of the close on that day, and the **result**.

        **Result:** **Correct** in green, **Missed** in red, or **Pending** when that
        session's close is not in the data yet. **Late** means it was made after that session
        had opened, so it does not count. A BUY is correct if the stock rose, a SELL if
        it was flat or fell, and a HOLD if it moved less than 0.75%.
        """,
    ),
    "sd_results": _t(
        "Results and dividends",
        """
        **What it is:** what this company sold, earned and paid out, as listed by PSX.

        - **Earned per share** is the profit after tax divided by the number of shares.
        - **Against a year before** compares with the same quarter or year one year earlier,
          because many businesses have strong and weak seasons.
        - **Q1 2027** means the first quarter of the company's own financial year 2027. For most
          PSX companies that year runs from July 2026 to June 2027.
        - **Part of the price** is the dividend divided by the share price just before it.

        The line at the top uses the whole group where the company owns others, such as HUBC or
        LUCK. The table shows the company's own accounts, because PSX's company page lists only
        those.

        A quarter gets its comparison once figures for the same quarter of the year before are
        saved, so older quarters can be empty.
        """,
    ),
    "sd_news": _t(
        "News for this stock",
        """
        **What it is:** the 15 newest headlines and PSX notices about this stock. Items marked
        "only names" are mostly market reports that list the stock among others, so their tag
        is about the market and not about this company.

        **How to read it:** the **POS / NEG / NEU** tag and the sentiment number (from -1, very
        negative, to +1, very positive) come from rules applied to the headline. The rules know
        that "profit up" is good and "inflation up" is bad, but they cannot judge how important
        a story is. Meeting calls, payments and filed reports are always NEU. Read the headline
        itself before acting on it.
        """,
    ),
    "sd_research": _t(
        "Research beside the forecast",
        """
        **What it is:** the newest research on this stock when its latest forecast was made. It
        is shown for comparison. The forecast itself does not use it.

        - **Stance:** the research recommendation, such as buy, hold or sell.
        - **Outlook 1-4 weeks:** the short-term view from -1 (very negative) to +1 (very
          positive).
        - **Risk:** 0 to 100, higher is riskier.
        - **Weight today:** how much the research still counts. It halves every 30 days, is
          multiplied by the research confidence and drops to zero after 120 days.
        - **Research date:** when the research was written.
        """,
    ),
    # ------------------------------------------------------------- performance
    "pf_window": _t(
        "Time window",
        """
        **What it is:** picks which scored predictions the numbers below use: those for
        sessions in the last **30 days**, the last **90 days**, or **all time**.

        **New model** shows only the forecasts of the shared model, which replaced the separate
        models on 24 December 2026.

        **How to use it:** a short window shows how the model is doing lately. A long window
        has more predictions, so its numbers are more reliable and jump around less.
        """,
    ),
    "pf_hit_rate": _t(
        "Hit rate",
        """
        **What it is:** the share of BUY and SELL calls that were right in the chosen window.
        A BUY is right if the stock rose, a SELL if it was flat or fell. HOLD calls are not
        part of it, because they do not say which way the price will go.

        **What counts:** one call per stock per market day, made before that day's market
        opened. Re-runs are counted once and late calls are left out.

        **How to read it:** green when it beats the **Simple rule** card, red when it does not.
        """,
    ),
    "pf_brier": _t(
        "Brier score",
        """
        **What it is:** a grade for the model's percentages. For each prediction it squares
        the gap between the chance of UP it gave and what happened (1 for up, 0 for not up),
        then averages.

        **How to read it:** **lower is better**, 0 is perfect. The number under it is the score
        for stating the same average chance every time. Below it (green) means the percentages
        contain some real information. Above it (red) means they do not.
        """,
    ),
    "pf_ece": _t(
        "Calibration error",
        """
        **What it is:** how far the model's stated chances are from what really happened, on
        average. It sorts predictions into ten groups by their chance of UP (0-10%, 10-20% and
        so on), compares each group's average stated chance with the share that really went
        up, and averages the gaps, weighting bigger groups more.

        **How to read it:** 0.050 means the stated chances are off by about 5 percentage
        points. Under **0.05** is good (green), **0.05 to 0.10** is fair (amber), above
        **0.10** is poor (red). A low error means you can take a "60%" roughly at face value.
        """,
    ),
    "pf_rule": _t(
        "Simple rule",
        """
        **What it is:** how often you would have been right by making the same call every time,
        always BUY or always SELL, on exactly the same stocks and days. The better of the two
        is shown.

        **Why it matters:** it is the number to beat. In a falling month always saying SELL is
        right most of the time, so a high hit rate alone proves nothing.

        **The line above the cards** says whether the model is ahead, and whether the lead is
        big enough to trust. Stocks move together, so each market day counts as one test. With
        fewer than 40 days, or a small lead, it can still be luck.
        """,
    ),
    "pf_calibration": _t(
        "Are the probabilities honest?",
        """
        **What it is:** a calibration chart. Predictions are grouped by the chance of UP the
        model gave. For each group, a dot shows the stated chance (across) against the share
        that really went up (up the side). Bigger dots have more predictions behind them.

        **How to read it:** the **dotted diagonal** is perfect honesty: when the model says
        60%, stocks rise 60% of the time.
        - Dots **above** the line: things went up more often than the model said, so it was
          too cautious.
        - Dots **below** the line: it was too optimistic.
        - A line of dots that is **flat** near the middle means the percentages tell you
          little.

        Hover a dot for its numbers. Small dots with few predictions can sit far from the
        line just by chance.
        """,
    ),
    "pf_daily_calls": _t(
        "Yesterday's calls vs. today's result",
        """
        **What it is:** every call the model made for one trading day, next to what each
        stock really did that day. It opens on the newest day that has closed. Use the
        **Session** box to look at earlier days, or at the next day's calls before it closes.

        **The columns:**
        - **Call** is what the model said: BUY, SELL or HOLD.
        - **Chance of UP** is how likely it said a rise was.
        - **Previous close** and **Close** are the prices before and on that day, and
          **Actual move** is the change between them.
        - **Went** says whether the stock closed up, down or flat.
        - **Result** is Right or Wrong. **Pending** means that day has not closed yet, or
          the daily run has not scored it yet. **Late** means the call was made after that
          market day had opened, so it does not count.

        **How it is scored:** a BUY is right when the stock closes higher than the day
        before. A SELL is right when it closes flat or lower. A HOLD is right when the move
        is smaller than 0.75% either way.

        **How to read it:** one day says very little, because a coin flip is right about
        half the time. Look at many days, or at the hit rate below.
        """,
    ),
    "pf_track_record": _t(
        "Track record by stock",
        """
        **What it is:** the same scores, split by stock, for the chosen window, sorted with
        the best hit rate first.

        **The columns:** **Scored** is how many predictions have a known result, **BUY/SELL**
        is how many of them were BUY or SELL calls, **Hit rate** is the share of those that
        were right, **Simple rule** is the share you would get by always making the same call
        on this stock, **Brier** is the probability score (lower is better) and **Last scored**
        is the newest session scored.

        **How to read it:** stocks with only a few scored predictions can show very high or
        very low rates by luck. Trust rows with more predictions. **Export** saves every scored
        prediction as a spreadsheet file.
        """,
    ),
    "bt_settings": _t(
        "Backtest settings",
        """
        **What it is:** a backtest replays a trading rule on this stock's past prices, as if
        you had followed it, after PSX costs (brokerage, fees and slippage, about 0.27% each
        time you buy or sell).

        **The settings:**
        - **Stock:** which price history to use.
        - **Strategy:** **Swing pullback** buys dips inside an uptrend and holds for days to
          weeks. **SMA crossover 10/30** holds while the 10-day average is above the 30-day
          average. **1-day momentum** holds the day after any up day. **Buy and hold** buys on
          day one and never sells.
        - **Starting cash:** the amount the replay begins with.
        - **Risk-free rate:** what a safe deposit pays per year. It is only used for the
          Sharpe ratio.

        Past results do not guarantee future ones.
        """,
    ),
    "bt_swing_rules": _t(
        "Swing rules",
        """
        **What it is:** the knobs of the swing pullback strategy. The defaults follow the
        written rules.

        - **ADX minimum:** how strong the trend must be. Higher means fewer, stronger trends.
        - **RSI pullback zone:** how far RSI must dip to count as a pullback.
        - **Relative volume:** how much busier than normal the buy day must be. 1.2 means 20%
          above the 20-day average.
        - **Risk per trade:** the share of your money you can lose if the stop is hit. This
          sets how many shares are bought.
        - **Stop (x ATR):** how far below the entry the stop loss sits, in units of the
          average daily range.
        - **Take half at (R):** sell half once the gain is this many times the risk.
        - **Trail the rest with:** the line that follows the price up for the other half.
        - **Time stop:** sell after this many sessions; 0 turns it off.
        - **KSE-100 above SMA 50:** only buy when the whole market is in an uptrend.
        """,
    ),
    "bt_total_return": _t(
        "Total return",
        """
        **What it is:** how much the starting cash grew or shrank over the whole period, after
        all trading costs. +25% means 1,000,000 PKR became 1,250,000 PKR.

        **How to read it:** compare it with **buy and hold**, which simply buys on the first
        day and keeps the shares. A strategy that makes less than buy and hold needs another
        reason to use it, such as much smaller drawdowns.
        """,
    ),
    "bt_cagr": _t(
        "CAGR",
        """
        **What it is:** the compound annual growth rate: the steady yearly return that would
        turn the starting cash into the final value over the same number of years.

        **How to read it:** it lets you compare periods of different length. Compare it with
        a bank deposit or the risk-free rate you set.
        """,
    ),
    "bt_sharpe": _t(
        "Sharpe ratio",
        """
        **What it is:** return per unit of risk. It takes the daily returns above the
        risk-free rate, divides their average by how much they swing, and scales that to a
        year.

        **How to read it:** below 0 means it earned less than the safe rate. About 0.5 is
        modest, 1 is good and above 2 is rare. A higher Sharpe means a smoother ride for the
        same return.
        """,
    ),
    "bt_max_drawdown": _t(
        "Max drawdown",
        """
        **What it is:** the worst fall from a peak in portfolio value to the lowest point
        after it, before a new peak. -20% means at one point you were 20% below your best
        value so far.

        **How to read it:** it shows the pain you would have had to sit through. Smaller
        (closer to 0) is better. Compare it with buy and hold's drawdown.
        """,
    ),
    "bt_win_rate": _t(
        "Win rate",
        """
        **What it is:** the share of completed trades (buy, then sell) that made money after
        costs. The note under it shows how many trades closed.

        **How to read it:** a win rate under 50% can still make money if winners are bigger
        than losers, and a high win rate can still lose money if the few losses are large.
        Look at it together with the average trade and total return. With only a handful of
        trades it means little.
        """,
    ),
    "bt_avg_r": _t(
        "Average trade (R)",
        """
        **What it is:** the average profit per trade, measured in **R**, the amount risked on
        that trade (the distance from the entry to the stop loss).

        **How to read it:** +1R means the average trade made as much as it risked. +0.5R
        means half of the risk on average. Above 0 means the rules made money per trade over
        this period. Below 0 means they lost.
        """,
    ),
    "bt_exposure": _t(
        "Time in market",
        """
        **What it is:** the share of sessions where the strategy held shares.

        **How to read it:** the swing strategy waits for specific setups, so it is often in
        cash. A low number means your money sits idle most of the time, which is one reason it
        can trail buy and hold in a rising market. Idle cash could earn deposit interest,
        which the backtest does not add.
        """,
    ),
    "bt_vs_bh": _t(
        "vs buy and hold",
        """
        **What it is:** the strategy's total return minus buy and hold's total return, in
        percentage points.

        **How to read it:** positive (green) means the strategy beat simply holding the
        stock. Negative (red) means holding would have made more.
        """,
    ),
    "bt_equity": _t(
        "Portfolio value",
        """
        **What it is:** the value of the replayed portfolio each day, in PKR. The shaded blue
        line is the strategy, the thin grey line is buy and hold with the same starting cash.

        **How to read it:** a line that climbs steadily is better than one that jumps. Flat
        stretches are times when the strategy was in cash. Where the blue line is above the
        grey line, the strategy was ahead at that point. Drag to zoom, double-click to reset.
        """,
    ),
    "bt_drawdown": _t(
        "Drawdown",
        """
        **What it is:** how far the strategy's portfolio was below its highest value so far,
        on each day.

        **How to read it:** 0% means it was at a new high. The deeper the red area, the bigger
        the loss from the peak at that time. Long red stretches mean a long wait to recover.
        """,
    ),
    "bt_trades": _t(
        "Trades",
        """
        **What it is:** every trade the replay made.

        For the **swing strategy** each row is one position: entry and exit dates, shares,
        entry price, stop price, average exit price, sessions held, profit or loss after costs
        in PKR, the result in R, and why it was closed (stop, target, trailing stop and so
        on).

        For the **other strategies** each row is one buy or sell with its price, costs and net
        value.

        **Export trades** saves the list as a spreadsheet file.
        """,
    ),
    "bt_universe": _t(
        "Same rules on every stock",
        """
        **What it is:** the same swing settings replayed on every stock that was in the
        KMI-30 index at some time, only on the days it was in the index. Testing only
        today's stocks would flatter the result, because today's list holds the winners.

        **How to read it:** it shows whether the rules work broadly or only on one stock. A
        rule that wins on one stock but loses on most is probably luck. Compare **Return** with
        **Buy and hold**, and **Max drawdown** with **B&H drawdown**, row by row.
        **Later return** and **Later B&H** cover only the last 30% of each stock's sessions,
        the part that matters most (see "Early vs later period").
        """,
    ),
    "bt_compare": _t(
        "Compare all strategies",
        """
        **What it is:** every strategy in the library, plus the swing pullback, replayed on
        every stock with the same costs, then averaged per strategy. Each row is next to
        buy and hold over exactly the same sessions. A stock counts only on the days it was
        in the KMI-30 index, so companies that later left the index are part of the test.

        **The columns:**
        - **Return / Buy and hold:** the whole period, averaged over stocks.
        - **Later return / Later B&H:** only the last 30% of each stock's sessions, the
          fairest test because no rule was tuned on it.
        - **Later vs B&H:** how far ahead of (or behind) buy and hold the strategy was in
          the later period. The table is sorted by this.
        - **Beat B&H later:** on how many stocks it beat buy and hold in the later period.
        - **In market:** share of sessions holding shares; the rest is in cash.

        **How to read it:** with this many strategies, one or two will look good by luck.
        Trust a strategy only if it beats buy and hold in the later period on most stocks,
        not just on average.
        """,
    ),
    "bt_periods": _t(
        "Early vs later period",
        """
        **What it is:** the same backtest cut in two. The early period is the first 70% of
        the sessions, the later period the last 30%. Each shows the strategy's return and
        buy-and-hold's return over exactly the same sessions.

        **Why it matters:** rules are chosen by looking at past charts, so they tend to fit
        the past well. The later period is the fairer test: if the strategy only wins early
        and loses later, its edge was probably luck. When many strategies are compared, trust
        the ones that also beat buy-and-hold in the later period.
        """,
    ),
    # ---------------------------------------------------------------- ranking
    "rk_table": _t(
        "Today's ranking",
        """
        **What it is:** every followed stock compared with the others by the same fixed rules.
        Nobody's opinion is in it, and not every stock can be a BUY.

        **The four groups count the same.** In each one a stock gets its place among all stocks,
        from 0 for the weakest to 100 for the best:
        - **Value:** earnings, book value and dividends for each rupee of the price.
        - **Quality:** return on book value, little interest-bearing debt, and profit that
          arrives as cash where that is known.
        - **Growth:** the newest result and the last full year against the year before.
        - **Momentum:** how the price did over twelve months, without the newest month.

        Known one-time gains and losses are left out of the earnings.

        **Rating:** **BUY** is one of the best 8 stocks that earns money and costs less than the
        middle fair value. **SELL** is one of the weakest 8 that loses money or costs more than
        it. Everything else is **HOLD**. **Research** is the rating of the newest research file.

        **Earnings swing a lot:** for these stocks, such as refineries, one very good or very bad
        year moves the fair value too much. They get a BUY only below the low fair value and a
        SELL only above the high one.

        **How far to trust it:** a simpler version of the rules (earnings for the price, yearly
        growth and momentum) was tested on 2023 to 2026 prices of 25 stocks, and the best ones
        did no better than the weakest ones. Use it to see strong and weak points
        of a stock, not as a promise.
        """,
    ),
    "rk_track": _t(
        "How earlier ratings did",
        """
        **What it is:** each BUY, HOLD and SELL of the research files and of our own ranking,
        compared with the KSE-100 after one, three and six months.

        **How it is counted:** from the first close after the rating, with dividends on both
        sides. The same rating repeated within four weeks is not counted again. Of our own
        ranking the first one of each month counts, and saved ratings are never changed.

        **How to read it:** plus 2 means that the stocks did 2 points better than the KSE-100. A
        good BUY is above zero and a good SELL is below it. With fewer than 30 finished ratings
        the result is mostly luck.
        """,
    ),
    "rk_shariah": _t(
        "Close to a Shariah limit",
        """
        **What it is:** followed stocks with a ratio close to a limit of the Shariah index, or
        past one that PSX allows as an exception.

        **Why it matters:** PSX checks the ratios twice a year. A stock that goes over a limit
        can leave the index, and then funds that follow the index sell it. The Research page
        shows all ratios of a stock.
        """,
    ),
    # ---------------------------------------------------------------- research
    "rs_overview": _t(
        "Latest research across stocks",
        """
        **What it is:** the newest valid research file for each stock, ranked best first.

        **The columns:** **Stance** and **Upside %** are the research recommendation and its
        estimated gain to fair value. **Sentiment** and **Outlook 1-4w** run from -1 to +1.
        **Risk** is 0 to 100. **Confidence** is how sure the research was.

        **Weighted outlook** is the short-term outlook times its weight: the weight halves
        every 30 days, is multiplied by confidence and is zero after 120 days. So fresh,
        confident, positive research ranks highest. **Stale** is ticked when the research is
        older than 30 days or no longer counts.
        """,
    ),
    "rs_files": _t(
        "Research files for this stock",
        """
        **What it is:** every research file saved for this stock, with its headline scores.

        **How to read it:** **Status OK** files are shown and compared, **INVALID** files are
        ignored (open the list of invalid files above to see why). **Video** says whether a
        research video exists for that date. Pick a file with **Research date** below to read
        it.
        """,
    ),
    "rs_history": _t(
        "Research scores over time",
        """
        **What it is:** how this stock's research scores changed from one research file to the
        next: overall sentiment, news sentiment, and the 1-4 week and 3-12 month outlooks.

        **How to read it:** every score runs from -1 (very negative) to +1 (very positive), and
        the dotted line is neutral. Lines moving up mean the view is improving.
        """,
    ),
    "rs_metrics": _t(
        "Research summary",
        """
        - **Stance:** the research recommendation.
        - **Fair value:** the price the research thinks the stock is worth.
        - **Upside:** how far the fair value is above (or below, if negative) the price.
        - **Sentiment:** overall tone from -1 (very negative) to +1 (very positive).
        - **Risk:** 0 to 100, higher is riskier.
        - **Confidence:** how sure the research was. It also scales how much the research
          counts in the ranking at the top of this page.
        """,
    ),
    "rs_weight": _t(
        "Research and the forecast",
        """
        **What it is:** a comparison only. The daily forecast comes from prices and trading
        volume. Research is not part of it, because there are too few research dates to learn
        from.

        **The weight** is how much this research counts in the ranking at the top of this page.
        It starts at the research confidence, halves every 30 days and becomes zero after 120
        days.

        The line under it says whether the research direction **agrees with** the latest
        signal, **disagrees**, or is neutral.
        """,
    ),
    "rs_fair": _t(
        "Fair value from our own calculation",
        """
        **What it is:** what a share may be worth, worked out the same way for every stock. No
        broker target prices are used.

        **Three ways, then their average:**
        - **Its own usual price:** what buyers paid for one rupee of its yearly earnings on a
          normal day of the last two years.
        - **The other stocks:** what the followed stocks cost today for one rupee of earnings.
        - **Its own capital:** what the book value is worth when it earns more or less than
          investors ask for. They ask for the State Bank rate plus 6 percent.

        **Low, middle and high** use weak, normal and strong earnings of the last years, without
        the one-time gains and losses that are listed under Numbers from PSX.

        **How to read it:** a price below the low value is cheap by these rules, a price above
        the high value is expensive. A wide range means that the earnings swing a lot, and then
        the middle value says little. It is not a forecast of the price.
        """,
    ),
    "rs_official": _t(
        "Numbers from PSX",
        """
        **What it is:** the earnings of the last twelve months as PSX published them.

        **Without one-time items** leaves out gains and losses that will not come back, such as
        tax of earlier years given back or a plant that was sold. It is shown where the
        research found one of at least a tenth of a year's earnings. The price / earnings, the
        fair value and the ranking use this number.

        **Two sets of accounts:** a company with subsidiaries publishes two results. **Group**
        counts the company and its subsidiaries, which is what a shareholder owns. **Company
        alone** leaves the subsidiaries out. The two can be far apart, so never compare a group
        number with a company number.

        **Price / earnings** is the price divided by those yearly earnings per share. **Return on
        book value** is the yearly earnings for each rupee of the shareholders' own money.
        **Dividend yield** counts the dividends of the last twelve months.
        """,
    ),
    "rs_shariah": _t(
        "Shariah screening",
        """
        **What it is:** the ratios that decide whether a company may stay in the Shariah index.
        PSX and Meezan Bank check them twice a year, around the end of May and November.

        **The limits:** interest-bearing debt and forbidden investments must each stay below 33
        percent of the assets, and forbidden income below 5 percent of the income. At least 25
        percent of the assets must be real things such as plants and stock, called illiquid
        assets. The debt limit was 37 percent before September 2026.

        **Close to the limit** means that a small change could push the company out of the
        index. **Past the limit** can still be allowed when PSX makes an exception, and then
        the reason is shown.
        """,
    ),
    "rs_cash": _t(
        "Cash and debt",
        """
        **What it is:** whether the profit really arrives as money.

        - **Cash per rupee of profit:** the cash that came in from the business, divided by the
          profit, over the years on file. Clearly below 1 for years is a warning sign.
        - **All debt / assets:** how much of the company is paid for with loans, Islamic
          financing included. **Interest-bearing part** is the share that counts against the
          Shariah limit. It stays empty when the accounts do not split the loans.
        - **Overdue energy bills / assets:** money that power and gas companies owe and have not
          paid on time, called circular debt. It counts as profit but cannot be spent.
        """,
    ),
    "rs_check": _t(
        "This research file against PSX",
        """
        **What it is:** each earnings-per-share number of this research file beside the two
        numbers that PSX published, so you can see which accounts the research used.

        - **Group** or **Company alone:** the number matches that one.
        - **Probably the group:** it is not the company alone, and PSX no longer lists the
          group for that period.
        - **Fits neither:** the number is likely wrong. Do not rely on it.
        - **PSX has no number:** the period is too old or not listed.
        """,
    ),
    "rs_details": _t(
        "Research details",
        """
        The tabs show the parts of the research file:
        - **Report:** the full written report.
        - **Scores:** every score in the file.
        - **Catalysts and risks:** things that could move the price up or down.
        - **News, Financials, Events:** the facts the research used and upcoming dates.
        - **Sources:** where each fact came from, with links.
        - **Raw JSON:** the file exactly as stored, plus any warnings.
        """,
    ),
    # ---------------------------------------------------------------- requests
    "rq_new": _t(
        "New request",
        """
        **What it is:** a form to ask for new work on one or more stocks.

        - **Deep research** is a full research report: news, results, dividends, valuation,
          catalysts, risks and scores. You read it on the Research page.
        - **Research video** turns the newest research for the stock into a narrated,
          animated video of a few minutes. It needs research first, so the form offers to
          request that too.

        Add a note if you want the work to focus on something. Each stock can only have one
        open request of each type.
        """,
    ),
    "rq_how": _t(
        "How a request gets done",
        """
        **What happens next:** the request is saved on this computer with a ready prompt.

        - Ask Claude in the project chat to do your research requests. Claude reads the queue
          on your laptop, runs the prompt and saves the files.
        - Or copy the prompt into Antigravity yourself.

        You do not need to close a request by hand: it is marked **Done** as soon as the
        research file or the video is saved.
        """,
    ),
    "rq_queue": _t(
        "Requests",
        """
        **What it is:** every request you have made, newest first.

        **Status:** **Waiting** means nobody has started it. **In progress** means the work
        has started. **Done** means the files are saved, and **Files** lists them. Open the
        Research page to read the research or watch the video. **Cancelled** requests are
        kept for the record.
        """,
    ),
    "rq_detail": _t(
        "One request",
        """
        **What it is:** the request you picked, with buttons to change its status and the
        exact prompt that does the work.

        Use **Mark in progress** when you start it yourself, **Mark done** if the work is done
        but the files were saved under a different name, and **Cancel request** if you no
        longer want it. Copy or download the prompt to run it yourself.
        """,
    ),
    # ---------------------------------------------------------------- pipeline
    "pl_last_run": _t(
        "Last run",
        """
        **What it is:** the date of the most recent daily update that really ran (test runs are
        ignored).

        **How to read it:** green "Finished" means every step worked. Red means some steps
        failed. The step list below shows which.
        """,
    ),
    "pl_last_ok": _t(
        "Last full success",
        """
        **What it is:** the most recent daily run where every step worked in one go.

        **How to read it:** if this date is old while "Last run" is recent, recent runs had
        failures, so some data may be stale.
        """,
    ),
    "pl_prices": _t(
        "Prices up to date",
        """
        **What it is:** how many tracked stocks have prices for the newest session on file.

        **How to read it:** "30 / 30" means all are current. Otherwise the stocks that are
        behind are named. Use the update button in the price table to fetch them.
        """,
    ),
    "pl_macro": _t(
        "Macro data",
        """
        **What it is:** the newest session in the macro data: USD/PKR, Brent oil, KSE-100 and
        State Bank of Pakistan rates.

        **How to read it:** it should match the newest trading day. An older date means the
        macro step failed or the sources had no new data.
        """,
    ),
    "pl_reference": _t(
        "Numbers to update by hand",
        """
        **What it is:** a reminder about four small tables that are kept by hand: the State
        Bank policy rate, monthly inflation, the PSX holiday list, and the list of stocks
        the app follows.

        **When it shows:** after a State Bank meeting that nobody has checked, when last
        month's inflation is missing, when this year's holiday list is not entered, or when
        PSX has changed the KMI-30 list. When everything is current, this box is hidden.

        **What to do:** update the file named in the message, or ask Claude to do it.
        """,
    ),
    "pl_predictions": _t(
        "Predictions logged",
        """
        **What it is:** how many predictions are stored, one per stock per session.

        **Duplicates ignored:** running the update twice for the same session logs a second
        prediction. The dashboard keeps the last one made before the market opened and counts
        the rest here.
        """,
    ),
    "pl_run_now": _t(
        "Run now",
        """
        **What it is:** buttons that start a job in the background on this computer.

        - **Run full pipeline:** all steps, carrying on past a failed step.
        - **Update all prices:** only fetch the newest prices.
        - **Score predictions:** check past predictions against the closes now on file.

        Progress and the log show at the top of the page. The buttons only work when you open
        the dashboard on the computer it runs on. Windows also runs the update every hour after
        the market closes.
        """,
    ),
    "pl_steps": _t(
        "Latest run, step by step",
        """
        **What it is:** each step of the newest daily run, in order: prices, news and
        announcements, macro data, features, predictions, the audit and paper trading.

        **How to read it:** green tick worked, grey dash skipped, red mark failed. The right
        side shows how long the step took, or when it was last rerun on its own. Failed steps
        show their error message below the list.

        **Rerun** runs just that one step again.
        """,
    ),
    "pl_price_table": _t(
        "Price data by stock",
        """
        **What it is:** for each stock, the newest session in its price file.

        **The columns:** **Last session** is the newest date on file, **Status** says "Up to
        date" (green) or "Behind" (amber), and **Has prediction** shows whether a signal
        exists for it.

        If some stocks are behind, a button above the table fetches only those.
        """,
    ),
    "pl_recent": _t(
        "Recent runs",
        """
        **What it is:** the last 30 runs logged in data/pipeline.log, newest first.

        **The columns:** when it **started**, the **result** (Success, Failed, Dry run for a
        test, or "rerun" when only some steps ran), which **steps failed**, and how many
        **seconds** it took.

        A pattern of the same step failing day after day points to a source that changed or
        is blocked.
        """,
    ),
    # ---------------------------------------------------------------- stock risk
    "sd_risk": _t(
        "Risk",
        """
        **What it is:** how much this stock could lose or gain over the next month, based
        on how it has actually moved over the last two years.

        - **VaR 95%, 1 month:** in 95 out of 100 simulated months the loss was smaller
          than this. One month in twenty was worse.
        - **Average loss in the worst 5%:** how bad those worst months were on average
          (expected shortfall). It is always bigger than the VaR.
        - **Likely range, 90%:** where the price ended in 90 of 100 simulated months.
        - **Chance higher in a month:** share of simulated months that ended above today.

        **Limits:** the simulation only knows the past two years. A shock bigger than
        anything in that window (a devaluation, a circuit-breaker week) is not in it.
        """,
    ),
    "sd_risk_cone": _t(
        "Risk cone",
        """
        **What it is:** thousands of possible paths for the next 21 sessions, drawn by
        replaying random 5-session stretches of the stock's own past daily moves. The
        dark band holds the middle half of the paths, the light band 90 of every 100.

        **How it is built:** prices are adjusted for splits, bonus issues and dividends
        first, so a bonus issue is not mistaken for a crash. Each simulated day is capped
        at PSX's 10% circuit limit. Replaying short stretches keeps calm and stormy spells
        together, as they happen in real markets.

        **How to read it:** a wide cone means a jumpy stock. The median path is not a
        forecast; it mostly shows the stock's past average drift.
        """,
    ),
    "sd_vol_gauge": _t(
        "Volatility now",
        """
        **What it is:** how jumpy the stock has been over the last 20 sessions, as a yearly
        figure, and where that sits against its own last three years.

        - **Calm** (green): quieter than three quarters of the past.
        - **Normal** (grey).
        - **Stormy** (red): jumpier than 80% of the past.

        **Why it matters:** volatility comes in spells. When the gauge is in the red, the
        risk cone and stop-losses should be read wider than usual.
        """,
    ),
    "sd_results_move": _t(
        "Expected move around results",
        """
        **What it is:** how big a move to expect in the three sessions after a results
        notice. PSX has no traded options, so there is no implied move to read; these are
        measured ones.

        - **From volatility now:** the average size of a 3-session move if the stock keeps
          moving as it has over the last 20 sessions.
        - **Typical 3-session move:** the usual size over the last two years.
        - **After past results:** the usual size after the stock's own past results
          notices in the stored news (needs at least 3).

        **How to read it:** if the results row is well above the typical one, results
        days move this stock a lot, so a position held through them carries extra risk.
        """,
    ),
    # ---------------------------------------------------------------- quant lab
    "ql_smart_money": _t(
        "Smart money test",
        """
        **What it is:** a check of whether the smart money score has said anything about
        what came next. Every session of every stock, while it was in KMI-30, is put in a
        bucket by its score, and
        the return over the next 5, 10 or 20 sessions is averaged per bucket.

        **How to read it:**
        - **vs usual** is the bucket's return minus that stock's own average return over
          the same horizon, which is what simply holding it earned. Positive for
          accumulation and negative for distribution would mean the score helps.
        - **AUC** is the chance that, of two sessions, the one followed by a rise had the
          higher score. 0.5 means no signal; 0.55 would already be useful.
        - The **later period** is the last 30 percent of sessions. Only trust a pattern
          that holds there too.

        Neighbouring sessions share most of their future window, so small gaps are noise.
        """,
    ),
    "ql_futures_test": _t(
        "Futures readings test",
        """
        **What it is:** how each stock did over the chosen horizon after each futures
        reading, compared with its own usual return over that horizon.

        **How to read it:** if leveraged buying is followed by positive numbers and
        leveraged selling by negative ones, in the later period too, the futures readings
        carry information. The AUC line checks the basis on its own: 0.5 means a higher
        basis says nothing about a rise.
        """,
    ),
    "ql_pairs": _t(
        "Pairs scanner",
        """
        **What it is:** every pair of KMI-30 stocks is tested for whether the gap between
        their prices keeps returning to normal (the Engle-Granger cointegration test, on
        the last two years).

        - **Test stat:** more negative is stronger. Below -3.34 passes at the 5% level.
        - **Before:** the same test on the two years before. A pair is **stable** when it
          passed both times.
        - **Half-life:** sessions for a gap to close halfway.
        - **Gap now:** how far the gap is from normal today, in standard deviations.

        **Why stable matters:** with 435 pairs, about 22 pass by chance alone. A pair that
        passes in two separate windows is far less likely to be luck.
        """,
    ),
    "ql_pair_rule": _t(
        "Long-only pair rule",
        """
        **What it is:** a replay of trading the gap without shorting. When the gap is 2
        standard deviations below normal, the first stock is cheap, so the rule holds it.
        When it is 2 above, it holds the second. It sells when the gap is back within half
        a standard deviation, or after 40 sessions.

        **How it is tested:** the hedge ratio and the normal gap come only from past
        prices, PSX costs are paid on every trade, and it is compared with holding half in
        each stock. The later 30% of sessions is the fairer test.

        **Limits:** a gap can widen for good reasons (a takeover, a bad result) and never
        close. The rule only ever buys, which suits a Shariah-compliant account.
        """,
    ),
    "ql_oil": _t(
        "Oil Money",
        """
        **What it is:** a study of whether Brent crude and the rupee drive the oil and gas
        explorers (OGDC, PPL, MARI). Their oil and gas sales are priced off international
        benchmarks in dollars, so their rupee earnings should follow Brent times USD/PKR.

        **Timing:** Brent's daily settlement comes after the PSX close, so on any day only
        yesterday's Brent move could have been traded on. The study keeps that in mind.
        """,
    ),
    "ql_oil_corr": _t(
        "How closely they move together",
        """
        **What it is:** correlation of daily (and weekly) returns, from -1 (opposite) to +1
        (in step). Zero means no link.

        - **Brent same day:** partly moves the PSX had already made before Brent settled.
        - **Brent day before:** the tradeable link.
        - **Brent leads, p:** a Granger test. Below 0.05 means yesterday's Brent moves help
          predict today's stock move beyond the stock's own past.
        - **Stock leads, p:** the same test the other way round, as a check.
        """,
    ),
    "ql_lead_lag": _t(
        "Lead-lag",
        """
        **What it is:** correlation of today's stock move with Brent's move a few sessions
        earlier (positive bars on the right) or later (on the left).

        **How to read it:** a tall bar at +1 means Brent moves first and the stock follows
        a day later. If the only tall bar is at 0, they react to the same news together
        and Brent gives no head start.
        """,
    ),
    "ql_rolling": _t(
        "Rolling correlation",
        """
        **What it is:** the correlation with Brent over the trailing year, day by day.

        **How to read it:** a link that comes and goes is not one to trade on. Watch for
        the line drifting towards zero, which means the stocks are following something
        else (circular debt, the policy rate, the index).
        """,
    ),
    "ql_oil_rule": _t(
        "Oil Money rule",
        """
        **What it is:** buys the stock when it trades 2 standard deviations below the
        level that Brent in rupees implies, from a fit on the last 6 months of the
        day-before Brent price. Sells when the gap is back within half a standard
        deviation, or after 30 sessions. Never shorts.

        **How to read it:** it is compared with buying and holding the stock over the same
        sessions, after PSX costs. The macro history is shorter than the price history, so
        there are few trades: treat the results as a first look.
        """,
    ),
    "ql_portfolio": _t(
        "Portfolio builder",
        """
        **What it is:** different rules for splitting money across the KMI-30 stocks,
        all long only, with a cap on any one stock.

        - **Equal weight:** the same amount in every stock.
        - **Inverse volatility:** more in calm stocks, less in jumpy ones.
        - **Minimum variance:** the mix with the smallest expected swings, using how the
          stocks move together. It tends to load up on a few calm stocks.
        - **Risk parity:** each stock adds the same share of the total risk.
        - **Maximum diversification:** the mix where stocks cancel out each other's swings
          the most.

        **How risk is measured:** from the last year of daily moves, with a statistical
        clean-up (shrinkage) so a year of data does not give extreme weights.
        """,
    ),
    "ql_weights": _t(
        "Today's weights",
        """
        **What it is:** what each scheme would hold today, from the last year of prices.

        - **Volatility a year:** how much the whole portfolio is expected to swing.
        - **Diversification:** average stock volatility divided by portfolio volatility.
          Higher means the stocks offset each other more.
        - **Effective stocks:** how many stocks the portfolio really behaves like. Thirty
          equal stocks give 30; a few big weights give far fewer.
        - **Largest risk share:** the biggest single stock's share of the total risk.

        These are not buy recommendations. They show how the risk would be spread.
        """,
    ),
    "ql_port_backtest": _t(
        "Rebalanced backtest",
        """
        **What it is:** each scheme replayed through history. At every rebalance the
        weights are worked out again from the year before only, the portfolio drifts with
        prices in between, and PSX costs are paid on what is bought and sold.

        **How to read it:** the fair comparison is with equal weight over the same sessions,
        especially in the later 30%. Minimum variance and risk parity usually aim for
        smaller drawdowns rather than higher returns, so check the volatility and the
        worst fall as well as the return.
        """,
    ),
    "ql_network": _t(
        "Which stocks move together",
        """
        **What it is:** the tree on the left joins every stock to the one it moves most
        like, using the fewest links. Stocks in the middle with many links move with the
        market; stocks at the edges move more on their own. Colours are groups of stocks
        that move together. The heat map shows every pair: blue moves together, red moves
        apart.

        **Why it matters:** holding several stocks from the same group adds less
        diversification than it looks. A portfolio spread across groups is safer.
        """,
    ),
}


_MD = re.compile(r"\*\*|__|`")


def _spoken(line: str) -> str:
    """Spell out symbols a voice would read badly or skip."""
    return (
        _MD.sub("", line)
        .replace("USD/PKR", "the dollar rate")
        .replace("USD / PKR", "U S dollar to rupee")
        .replace("data/pipeline.log", "the pipeline log file")
        .replace("30 / 30", "30 out of 30")
        .replace(" · ", ", ")
        .replace("×", " times ")
        .replace("%", " percent")
        .replace("1-4", "1 to 4")
        .replace("3-12", "3 to 12")
        .replace("0-10", "0 to 10")
        .replace("10-20", "10 to 20")
        .replace("-1 ", "minus 1 ")
        .replace("-1,", "minus 1,")
        .replace("+1", "plus 1")
        .replace("PKR", "rupees")
        .replace("B&H", "buy and hold")
        .replace("(x ATR)", "(times ATR)")
        .replace("/", " or ")
    )


def speech_text(t: HelpTopic) -> str:
    """The topic as plain sentences for the read-aloud voice."""
    title = _spoken(t.title)
    out = [title if title.endswith(("?", "!", ".")) else title + "."]
    for raw in t.body.splitlines():
        line = raw.strip()
        if not line:
            continue
        is_item = line.startswith("- ")
        line = _spoken(line[2:] if is_item else line)
        if is_item and not out[-1].endswith((".", ":", "!", "?")):
            out[-1] += "."
        out.append(line)
    joined = " ".join(out)
    return re.sub(r"\s+", " ", joined).replace(" percent percent", " percent").strip()
