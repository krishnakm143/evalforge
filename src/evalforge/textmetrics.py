"""Pure-Python text similarity metrics (no network, no model downloads)."""
from __future__ import annotations

import json
import re
import string
import unicodedata
from collections import Counter
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")
_ARTICLES = {"a", "an", "the"}
_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def to_text(value: Any) -> str:
    """Render any target output as text. Never raises: sets, objects and mixed-type keys fall back to str()."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # e.g. {1: "a", "b": 2} cannot be key-sorted, or a circular reference
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)


def json_safe(value: Any) -> Any:
    """Return ``value`` if it survives a JSON round trip unchanged in type, else a JSON-safe copy (or its text)."""
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return to_text(value)


def _is_punct(ch: str) -> bool:
    return ch in string.punctuation or unicodedata.category(ch)[0] == "P"


def normalize(text: str) -> str:
    """NFKC, lowercase, drop punctuation and articles, collapse whitespace (SQuAD-style, Unicode-aware)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if _is_punct(ch) else ch for ch in text)
    return " ".join(t for t in text.split() if t not in _ARTICLES)


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x3040 <= cp <= 0x30FF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F)


def _unicode_tokens(text: str) -> list[str]:
    """Same rules as the ASCII regex, for any script: letters/digits plus combining marks (Devanagari
    matras, accents) form a word, inner . ' - join words, and each CJK ideograph or kana is its own token
    (those scripts have no spaces, so character tokens are the usual choice for overlap metrics)."""
    tokens: list[str] = []
    cur: list[str] = []
    n = len(text)

    def flush() -> None:
        if cur:
            tokens.append("".join(cur))
            cur.clear()

    for i, ch in enumerate(text):
        if _is_cjk(ch):
            flush()
            tokens.append(ch)
            continue
        cat = unicodedata.category(ch)[0]
        if cat in "LN" or (cat == "M" and cur):
            cur.append(ch)
        elif (ch in ".'-" and cur and i + 1 < n and unicodedata.category(text[i + 1])[0] in "LN"
              and not _is_cjk(text[i + 1])):
            cur.append(ch)
        else:
            flush()
    flush()
    return tokens


def tokenize(text: str) -> list[str]:
    text = text.lower()
    raw = _TOKEN.findall(text) if text.isascii() else _unicode_tokens(unicodedata.normalize("NFKC", text))
    return [t for t in raw if t not in _ARTICLES]


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred and not ref:  # nothing tokenisable (emoji, symbols): fall back to comparing the raw text
        return float(prediction.strip() == reference.strip())
    if not pred or not ref:
        return 0.0
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def lcs_len(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(prediction: str, reference: str, beta: float = 1.2) -> float:
    """ROUGE-L F-measure over word tokens (Lin, 2004)."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return float(not pred and not ref and prediction.strip() == reference.strip())
    # tokens absent from the reference can never be part of the LCS: dropping them first gives the exact
    # same LCS while turning a long, verbose output from O(len(pred) * len(ref)) work into almost none
    vocab = set(ref)
    lcs = lcs_len([t for t in pred if t in vocab], ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return (1 + beta**2) * precision * recall / (recall + beta**2 * precision)


def tfidf_cosine(a: str, b: str) -> float:
    """Character n-gram TF-IDF cosine similarity: robust to inflection and small rewordings."""
    if not a.strip() or not b.strip():
        return float(a.strip() == b.strip())
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
    m = vec.fit_transform([a, b])
    return float(cosine_similarity(m[0], m[1])[0, 0])


def parse_json(text: Any, lenient: bool = False) -> Any:
    """Parse JSON output. ``lenient`` strips markdown code fences that chat models like to add."""
    if not isinstance(text, str):
        return text
    if lenient:
        m = _FENCE.match(text)
        if m:
            text = m.group(1)
    return json.loads(text)


def content_words(text: str, min_len: int = 4) -> list[str]:
    return [t for t in tokenize(text) if len(t) >= min_len and t not in STOPWORDS]


STOPWORDS = frozenset(
    """about above after again against also because been before being below between both could does
    doing down during each from further have having here into itself just more most must only other
    over same should some such than that their them then there these they this those through under
    until very were what when where which while will with would your yours answer response mentions
    mention states state says explains explain user customer correct correctly politely clearly
    includes include provides provide tells""".split()
)
