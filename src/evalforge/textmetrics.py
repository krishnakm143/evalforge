"""Pure-Python text similarity metrics (no network, no model downloads)."""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from typing import Any

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")
_ARTICLES = {"a", "an", "the"}
_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace (SQuAD-style)."""
    text = text.lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    return " ".join(t for t in text.split() if t not in _ARTICLES)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _ARTICLES]


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def _lcs_len(a: list[str], b: list[str]) -> int:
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
        return float(pred == ref)
    lcs = _lcs_len(pred, ref)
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
