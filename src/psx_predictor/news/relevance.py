"""Decide whether a news item matters for this project: a followed company, the Pakistani
market or economy, or neither (foreign markets, sport, politics, general news)."""

from __future__ import annotations

import re

COMPANY = "COMPANY"
MARKET = "MARKET"
OTHER = "OTHER"

_I = re.IGNORECASE

# The exchange itself. "Stocks" or "equities" alone needs the KSE-100 in the opening lines.
_EXCHANGE = re.compile(r"\b(?:PSX|KSE-?\s?(?:100|30)|KMI-?\s?30|Pakistan Stock Exchange)\b", _I)
_SHARES = re.compile(r"\b(?:stocks?|equit(?:y|ies)|bourse|shares?|investors?)\b", _I)

_PAKISTAN = re.compile(
    r"\b(?:Pakistan(?:i|['’]s)?|SBP|State Bank|FBR|Nepra|Ogra|SECP|ECC|IPPs?|DISCOs?|PIA|"
    r"Karachi|Islamabad|Lahore|Punjab|Sindh|Balochistan|KP|PM Shehbaz|Shehbaz|Aurangzeb|Leghari|"
    r"SIFC|PTA|KIBOR|SNGPL|SSGC|K-Electric|Reko Diq|Port Qasim|FY2\d|Rs\s?[\d.,]+\s?\w*)\b",
    _I,
)
_FOREIGN = re.compile(
    r"\b(?:India(?:n|['’]s)?|RBI|Nifty|Sensex|Sri Lankan?|Bangladesh\w*|Nepal|China(?:['’]s)?|"
    r"Chinese|Yuan|Japan(?:ese|['’]s)?|Nikkei|Korean?|Hong Kong|Taiwan|Singapore['’]?s?|"
    r"Thai(?:land)?(?:['’]s)?|Vietnam(?:['’]s)?|Malaysian?|Indonesian?|Philippines?|Asian? shares|"
    r"Asia(?:['’]s)?|Australian?(?:['’]s)?|Aussie|New Zealand|NZ|RBA|European?|Euro(?:pe)?|ECB|EU|"
    r"UK(?:['’]s)?|Britain|British|FTSE|German[y]?|DAX|French|France|Spain|Italy|Swiss|Russian?|"
    r"Turkish|Turkey|Turkiye|Gulf|Saudi|UAE|Dubai|Qatari?|Egypt(?:ian)?|Iran(?:ian)?|Iraq|"
    r"South African?|Brazil|Canada|US|U\.S\.|American?|Fed(?:['’]s)?|Wall St(?:reet)?|Nasdaq|"
    r"S&P|Dow|Treasury yields?|Trump|Global|World)\b"
)
_ECONOMY = re.compile(
    r"\b(?:policy rate|interest rates?|monetary policy|inflation|CPI|SPI|IMF|EFF|RSF|"
    r"(?:foreign )?(?:exchange )?reserves|current account|trade deficit|exports?|imports?|"
    r"remittances?|rupee|T-bills?|treasury bills?|PIBs?|sukuk|bonds?|eurobond|budget|taxes|tax|"
    r"levy|circular debt|power sector|industrial tariff|(?:power|gas|electricity) tariffs?|"
    r"petrol|diesel|petroleum|RLNG|LNG|LPG|refiner(?:y|ies)|oil sales|oil imports?|urea|"
    r"fertili[sz]ers?|cement|steel|textiles?|cotton|sugar|coal|car sales|auto(?:s|mobile)?|"
    r"tractors?|factor(?:y|ies)|industry|industrial|manufacturing|LSM|econom(?:y|ic)|GDP|growth|"
    r"investment|FDI|privati[sz]ation|loans?|credit|financing|banks?|banking|ADB|World Bank|"
    r"mining|minerals?|IT services|services exports|business confidence|tariffs?)\b",
    _I,
)
_NOT_BUSINESS = re.compile(
    r"\b(?:cricket|test match|PSL|IPL|T20|ODI|wicket\w*|Olympi\w+|football|FIFA|terror\w*|"
    r"killed|injured|blast|court|bail|Imran|JUI-F|PTI|JI|hospital|film|movie|school|"
    r"commemorative coin|coin to|gold price|gold loses|gold gains|per tola|bullion)\b",
    _I,
)
LEAD_CHARS = 600


def scope_of(headline: str, body: str = "", about: list[str] | None = None) -> str:
    """COMPANY when the item is about a followed company, MARKET for the PSX and the Pakistani
    economy, otherwise OTHER.

    The headline decides. The opening lines are only used to tell which country a headline
    such as "Stocks recover" or "Inflation edges up to 9.7pc" talks about.
    """
    if about:
        return COMPANY
    if _EXCHANGE.search(headline):
        return MARKET
    if _NOT_BUSINESS.search(headline):
        return OTHER
    lead = body[:LEAD_CHARS]
    foreign = _FOREIGN.search(headline) is not None
    local = _PAKISTAN.search(headline) is not None
    if _SHARES.search(headline) and not foreign and _EXCHANGE.search(lead):
        return MARKET
    if not _ECONOMY.search(headline):
        return OTHER
    if local:
        return MARKET
    if foreign:
        return OTHER
    return MARKET if _PAKISTAN.search(lead) else OTHER
