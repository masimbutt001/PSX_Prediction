"""Word-based sentiment for financial news, aware of what is moving and in which direction.

"KSE-100 down 600 points" is bad, "inflation down to 5%" is good and "petrol price up Rs 5" is
bad, so a word list alone gets the sign wrong. Each headline is read in three passes:

1. Fixed phrases with a known meaning ("profit-taking", "gives up early gains").
2. Direction words (up, rises, sheds, cuts). Their sign flips when the thing that moves is a
   cost or a worry, such as inflation, a deficit or political uncertainty. The thing that
   moves is looked for in the same clause only: in "stocks falter on uncertainty" it is the
   stocks that falter.
3. Words that are good or bad on their own (discovery, default, crisis).

Only headlines and notice titles are read. Full articles quote many people about many
things, and scoring their text made the result worse. It is a quick hint, not a judgement: it
cannot weigh how much a story matters.
"""

import math
import re
from dataclasses import dataclass, field

UP_WORDS: frozenset[str] = frozenset(
    "up higher rise rises rose rising risen gain gains gained gaining climb climbs climbed "
    "climbing surge surges surged surging jump jumps jumped jumping soar soars soared soaring "
    "rally rallies rallied rallying advance advances advanced rebound rebounds rebounded "
    "bounce bounces bounced recover recovers recovered recovery recoveries increase increases "
    "increased increasing grow grows grew growing expand expands expanded expansion "
    "improve improves improved improvement improvements strengthen strengthens strengthened "
    "uptick widen widens widened raise raises raised hike hikes hiked boost boosts boosted "
    "accelerate accelerates accelerated double doubles doubled".split()
)
DOWN_WORDS: frozenset[str] = frozenset(
    "down lower fall falls fell falling fallen drop drops dropped dropping decline declines "
    "declined declining plunge plunges plunged plunging slump slumps slumped slip slips slipped "
    "slipping slide slides slid sliding shed sheds shedding lose loses lost losing tumble "
    "tumbles tumbled sink sinks sank dip dips dipped retreat retreats retreated crash crashes "
    "crashed ease eases eased easing narrow narrows narrowed shrink shrinks shrank decrease "
    "decreases decreased decreasing reduce reduces reduced reduction cut cuts cutting slash "
    "slashes slashed trim trims trimmed weaken weakens weakened falter falters faltered "
    "deteriorate deteriorates deteriorated slow slows slowed slowdown "
    "contraction lowers lowered slower".split()
)
# Things that are bad when they rise and good when they fall.
COST_SUBJECTS: frozenset[str] = frozenset(
    "inflation cpi spi deficit deficits debt debts loss losses arrears uncertainty uncertainties "
    "tension tensions concern concerns worry worries fear fears risk risks tariff tariffs tax "
    "taxes levy duty duties cost costs rate rates yield yields kibor unemployment smuggling "
    "theft petrol diesel rlng lng lpg electricity fuel flour default defaults shortage shortages "
    "outflow outflows expenses crisis price prices t-bill t-bills".split()
)
# Things that are good when they rise.
GOOD_SUBJECTS: frozenset[str] = frozenset(
    "profit profits profitable profitability earnings revenue revenues sales exports export "
    "remittances remittance reserves dividend dividends production output inflow inflows "
    "investment surplus margins payout growth".split()
)
# Things whose rise or fall is neither good nor bad by itself.
NEUTRAL_SUBJECTS: frozenset[str] = frozenset("import imports gold tola oil crude".split())
# Only a change in something named counts for these ("deficit narrows", not "easing of rules").
NEEDS_SUBJECT: frozenset[str] = frozenset(
    "ease eases eased easing narrow narrows narrowed widen widens widened expansion "
    "improvement improvements".split()
)
# Verbs that officials use about plans: half weight.
SOFT_WORDS: frozenset[str] = frozenset(
    "boost boosts boosted expand expands expanded strengthen strengthens strengthened improve "
    "improves improved".split()
)
POSITIVE_FINANCIAL_WORDS: frozenset[str] = frozenset(
    "beat beats beating upgrade upgraded upgrades bullish bulls boom booming bonus acquisition "
    "optimism optimistic highest outperform outperformed milestone success successful discovery "
    "discover discovers discovered discovering buyback breakthrough buying cheaper relief "
    "approves approval".split()
)
NEGATIVE_FINANCIAL_WORDS: frozenset[str] = frozenset(
    "defaulted warning warns warned shutdown shutdowns downgrade downgraded downgrades bearish "
    "bears penalty penalties fined fine lowest downside underperform underperformed dispute "
    "conflict halt halts halted suspension suspended weakness struggle struggles struggling "
    "sluggish cautious panic selling sell-off selloff attack attacks shock "
    "rattles rattled hit hits violations probe sanctions drags drag weighs weigh woes misses "
    "missed negative shut setback".split()
)
NEGATION_WORDS: frozenset[str] = frozenset(
    "not no never failed fail fails without cannot hardly barely denies rejects".split()
)
INTENSIFIER_WORDS: frozenset[str] = frozenset(
    "record sharp sharply massive massively substantial substantially historic huge "
    "significantly significant steep steeply intense".split()
)
SOFTENER_WORDS: frozenset[str] = frozenset("marginal marginally slight slightly".split())

GOOD_SUBJECT_WEIGHT = 0.4
SOFT_WEIGHT = 0.5
# Words before and after a direction word in which its subject is looked for.
SUBJECT_BEFORE = 4
SUBJECT_AFTER = 3
LABEL_THRESHOLD = 0.10
# Share of the points kept when the headline says that prices ended about unchanged.
FLAT_SHARE = 0.4

_I = re.IGNORECASE
# Small moves written with "up" or "down", rewritten before "up to" is dropped.
REWRITES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:edges?|inch(?:es)?|ticks?|moves?|goes)\s+up\b", _I), "rises"),
    (re.compile(r"\b(?:edges?|inch(?:es)?|ticks?|moves?|goes)\s+down\b", _I), "falls"),
]
# (pattern, points, name). The matched words are removed before the word pass.
_PHRASE_TABLE: list[tuple[str, float, str]] = [
    (r"\bprofit[- ]taking\b", -1.0, "profit-taking"),
    (
        r"\b(?:gives? up|gave up|erases?d?|wipes? out|pares?d?|trims?|halts?|stalls?|ends?|"
        r"snaps?|caps?|loses? out on)\s+(?:\w+\s+){0,2}(?:gains?|rally|recovery|momentum)\b",
        -1.0,
        "gains lost",
    ),
    (r"\b(?:recovery|rally|gains?)\s+(?:stalls?|fades?|fizzles?|falters?)\b", -1.0, "rally fades"),
    (
        r"\b(?:recoups?|recovers?|erases?d?|trims?|pares?d?|narrows?)\s+(?:\w+\s+){0,2}"
        r"loss(?:es)?\b",
        1.0,
        "losses recovered",
    ),
    (
        r"\b(?:bounces? back|rebounds?|recovers?)\s+(?:after|from)\s+(?:\w+\s+){0,2}"
        r"(?:loss(?:es)?|rout|sell-?off)\b",
        1.0,
        "bounces back",
    ),
    (r"\bfail(?:s|ed)? to (?:lift|cheer|boost|revive|impress)\b", -1.0, "fails to lift"),
    (r"\bbears? take charge\b", -1.0, "bears take charge"),
    (r"\bforce majeure\b", -1.0, "force majeure"),
    (r"\brisks? losing\b", -1.0, "risks losing"),
    (r"\b(?:sell-?off|panic selling|heavy selling|intense selling)\b", -1.5, "sell-off"),
    (r"\bin(?:to)? (?:the )?red\b", -1.0, "in the red"),
    (r"\bin(?:to)? (?:the )?green\b", 1.0, "in the green"),
    (r"\bhits?\s+(?:\S+\s+){0,3}(?:highs?|record|peak)\b", 1.0, "hits a high"),
    (r"\bhits?\s+(?:\S+\s+){0,3}lows?\b", -1.0, "hits a low"),
    (r"\b(?:[\d.]+\s?(?:pc|%|per ?cent)|strong|robust|solid)\s+growth\b", 1.0, "growth"),
    (r"\bcontract(?:s|ed) by\b", -1.0, "contracts"),
    (r"\bvolatil(?:e|ity)\b", -0.2, "volatile"),
    # Neutral wording that contains words from the lists below.
    (r"\b(?:raises?|raised)\s+(?:Rs|PKR|US\$|\$)\s?[\d.,]+", 0.0, "borrows"),
    (r"\bprofit after tax\b|\bearnings per share\b|\bsales tax\b", 0.0, "terms"),
    (r"\brights? (?:issue|shares?)\b", 0.0, "right shares"),
    (r"\bup to\b|\bset(?:s|ting)? up\b", 0.0, "up to"),
    # "Up" and "down" count only next to a number or at the end: not "sets up", "speed up".
    (
        r"\b(?:up|down)\b(?!\s+(?:(?:by|over|nearly|almost|around|about|more|than|further|"
        r"another|to)\s+)*(?:Rs|Re|US\$|\$)?\s?\d)(?!\s*(?:[,;:.]|$))"
        r"(?!\s+(?:sharply|slightly|marginally|on|in|as|amid|after)\b)",
        0.0,
        "up or down",
    ),
]
PHRASES = [(re.compile(p, _I), points, name) for p, points, name in _PHRASE_TABLE]
_FLAT = re.compile(r"\b(?:flat|mixed|muted|steady|unchanged|little changed|status quo)\b", _I)
# A word that starts a new clause, or punctuation: the subject of a verb is not beyond it.
_CLAUSE_BREAK = "|"
_CLAUSE = re.compile(
    r"\s(?:amid|as|after|despite|on|due to|while|but|over|following|ahead of|when)\s|[,;:]", _I
)


@dataclass(frozen=True)
class SentimentResult:
    """Quantitative evaluation of financial text sentiment."""

    score: float  # [-1.0, +1.0]
    label: str  # "POSITIVE", "NEGATIVE", "NEUTRAL"
    confidence: float  # [0.0, 1.0]
    positive_tokens: list[str] = field(default_factory=list)
    negative_tokens: list[str] = field(default_factory=list)


def _result(raw: float, pos: list[str], neg: list[str]) -> SentimentResult:
    score = round(math.tanh(raw / 2.5), 4)
    found = len(pos) + len(neg)
    if not found or abs(score) < LABEL_THRESHOLD:
        label = "NEUTRAL"
    else:
        label = "POSITIVE" if score > 0 else "NEGATIVE"
    confidence = min(0.6 + 0.1 * found, 0.95) if found else 0.5
    return SentimentResult(score, label, round(confidence, 2), pos, neg)


class FinancialSentimentAnalyzer:
    """Reads the sentiment of a headline or a short text by rules."""

    def __init__(self) -> None:
        # Keep "sell-off" whole; split "KSE-100" and numbers away.
        self._word_regex = re.compile(r"\||[a-zA-Z]+(?:-[a-zA-Z]+)*")

    def analyze(self, text: str) -> SentimentResult:
        """Score one text (a headline, a notice title or a sentence)."""
        raw, pos, neg = self._raw(text)
        return _result(raw, pos, neg)

    def _raw(self, text: str) -> tuple[float, list[str], list[str]]:
        """Points for a text, with the words that gave them."""
        pos: list[str] = []
        neg: list[str] = []
        if not text or not text.strip():
            return 0.0, pos, neg
        total = 0.0
        flat = _FLAT.search(text) is not None
        for pattern, plain in REWRITES:
            text = pattern.sub(plain, text)
        for pattern, points, name in PHRASES:
            text, hits = pattern.subn(" ", text)
            if hits and points:
                total += points
                (pos if points > 0 else neg).append(name)
        text = _CLAUSE.sub(f" {_CLAUSE_BREAK} ", text)

        tokens = [w.lower() for w in self._word_regex.findall(text)]
        moved: set[int] = set()  # subjects already used by a direction word
        directed = False
        for i, token in enumerate(tokens):
            if token not in UP_WORDS and token not in DOWN_WORDS:
                continue
            subject = self._subject(tokens, i)
            if subject is None and token in NEEDS_SUBJECT:
                continue
            points = 1.0 if token in UP_WORDS else -1.0
            name = token
            if subject is not None:
                moved.add(subject)
                name = f"{tokens[subject]} {token}"
                if tokens[subject] in NEUTRAL_SUBJECTS:
                    continue
                if tokens[subject] in COST_SUBJECTS:
                    points = -points
            if token in SOFT_WORDS:
                points *= SOFT_WEIGHT
            directed = True
            total += self._add(tokens, i, points, name, pos, neg)
        for i, token in enumerate(tokens):
            if i in moved:
                continue  # the direction word already carries the sign
            if token in _GOOD_ALONE:
                total += self._add(tokens, i, GOOD_SUBJECT_WEIGHT, token, pos, neg)
            elif token in POSITIVE_FINANCIAL_WORDS:
                total += self._add(tokens, i, 1.0, token, pos, neg)
            elif token in NEGATIVE_FINANCIAL_WORDS:
                total += self._add(tokens, i, -1.0, token, pos, neg)
            elif token in _BAD_ALONE:
                total += self._add(tokens, i, -SOFT_WEIGHT, token, pos, neg)
        if flat and not directed:
            total *= FLAT_SHARE
        return total, pos, neg

    @staticmethod
    def _subject(tokens: list[str], i: int) -> int | None:
        """Position of the nearest thing that moves, in the same clause as word ``i``."""
        known = COST_SUBJECTS | GOOD_SUBJECTS | NEUTRAL_SUBJECTS
        near: list[int] = []
        for steps in (
            range(i - 1, max(-1, i - 1 - SUBJECT_BEFORE), -1),
            range(i + 1, min(len(tokens), i + 1 + SUBJECT_AFTER)),
        ):
            for j in steps:
                if tokens[j] == _CLAUSE_BREAK or (j > i and tokens[j] == "and"):
                    break
                if tokens[j] in known:
                    near.append(j)
        # A named subject beats the bare word "price"; then the nearer one wins.
        return min(
            near, key=lambda j: (tokens[j] in ("price", "prices"), abs(j - i), j), default=None
        )

    @staticmethod
    def _add(
        tokens: list[str], i: int, points: float, name: str, pos: list[str], neg: list[str]
    ) -> float:
        before = tokens[max(0, i - 3) : i]
        if any(w in INTENSIFIER_WORDS for w in before[-2:]):
            points *= 1.5
        if any(w in SOFTENER_WORDS for w in [*before[-2:], *tokens[i + 1 : i + 2]]):
            points *= SOFT_WEIGHT
        if any(w in NEGATION_WORDS for w in before):
            # "not a loss" is only mildly good news.
            points *= -1.0 if points > 0 else -0.8
            name = f"not_{name}"
        (pos if points > 0 else neg).append(name)
        return points


# Good news that leans positive without a direction word ("declares dividend").
_GOOD_ALONE = frozenset(
    "profit profits profitable profitability dividend dividends surplus inflow inflows "
    "payout".split()
)
# Worries that lean negative without any direction word next to them.
_BAD_ALONE = frozenset(
    "loss losses deficit deficits uncertainty uncertainties tension tensions concern concerns "
    "worry worries fear fears crisis shortage shortages default defaults smuggling outflow "
    "outflows debt debts".split()
)
