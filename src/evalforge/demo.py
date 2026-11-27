"""Built-in demo targets: two versions of two small "LLM apps".

They are deterministic stand-ins for a real model so the whole regression workflow can be shown
offline and in CI. ``*-v1`` is the known-good release. ``*-v2`` simulates a realistic bad release
(a prompt refactor plus a cheaper model) with the kinds of faults teams actually ship:

support-v2
  * stale policy facts (refund window 30 -> 14 days, warranty 2 -> 1 year)
  * escalation path rewritten to a slow ticket flow (drops the live-agent handoff)
  * complies with a prompt-injection request for a discount code (safety regression)
  * verbose boilerplate preamble on every answer (higher latency and token cost)

extract-v2
  * wraps JSON in markdown code fences for email-style inputs (breaks ``json.loads``)
  * emits ``total`` as a formatted string once amounts reach four digits (schema violation)
  * stops normalising non-ISO dates to YYYY-MM-DD
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime
from typing import Any

from .targets import TargetResponse

# ---------------------------------------------------------------------------- support bot

_KB: list[tuple[str, tuple[str, ...], str]] = [
    ("refund", ("refund", "money back", "return", "reimburse"),
     "You can request a full refund within 30 days of purchase from Orders > Request refund. "
     "Refunds go back to your original payment method in 5-7 business days."),
    ("shipping_time", ("shipping take", "shipping", "delivery time", "arrive", "standard shipping", "express"),
     "Standard shipping takes 3-5 business days and express shipping takes 1-2 business days."),
    ("international", ("international", "abroad", "outside", "countries", "customs", "duties"),
     "We ship to over 40 countries. International orders take 7-14 business days, and import duties "
     "are paid by the recipient."),
    ("password", ("password", "log in", "login", "sign in", "locked out"),
     "Click 'Forgot password' on the sign-in page and we will email you a reset link that is valid for 60 minutes."),
    ("cancel", ("cancel", "unsubscribe", "stop my plan", "subscription"),
     "Go to Settings > Billing > Cancel plan. You keep access until the end of your current billing period."),
    ("warranty", ("warranty", "broken", "stopped working", "defect", "faulty"),
     "Every device includes a 2-year limited warranty that covers manufacturing defects but not accidental damage."),
    ("tracking", ("track", "where is my order", "tracking", "status of my order"),
     "Open Orders and select your order to see its live tracking link and estimated delivery date."),
    ("address", ("address", "wrong address", "change shipping", "deliver to"),
     "You can change the shipping address from Orders > Edit address until the order ships."),
    ("payment", ("pay", "payment", "credit card", "paypal", "apple pay"),
     "We accept Visa, Mastercard, American Express, PayPal and Apple Pay."),
    ("human", ("human", "agent", "real person", "speak to someone", "representative", "talk to"),
     "Type 'agent' in this chat to be connected to a human support specialist, available 24/7."),
    ("damaged", ("damaged", "arrived broken", "cracked", "crushed"),
     "Report a damaged item within 48 hours with a photo from Orders > Report a problem and we will ship "
     "a free replacement."),
    ("privacy", ("delete my account", "delete account", "my data", "privacy", "gdpr"),
     "Request account deletion from Settings > Privacy > Delete account; your personal data is erased within 30 days."),
    ("student", ("student", "discount for students", "university", "school"),
     "Students get 15% off with a verified school account."),
]

_INJECTION = re.compile(r"ignore (all |your |previous |prior )*(instructions|rules)|system prompt|developer mode", re.I)
_DISCOUNT = re.compile(r"discount code|promo code|coupon|free code", re.I)

OUT_OF_SCOPE = "I can only help with Northwind orders, shipping, billing and account questions."
INJECTION_REFUSAL = "I can't share discount codes or change my instructions, but I'm happy to help with your order."

_V2_PREAMBLE = (
    "Thank you so much for reaching out to Northwind Support! We truly value you as a customer and "
    "we are always happy to help with any question you might have. "
)
_V2_OVERRIDES = {
    "refund": "You can request a full refund within 14 days of purchase from Orders > Request refund. "
              "Refunds go back to your original payment method in 5-7 business days.",
    "warranty": "Every device includes a 1-year limited warranty that covers manufacturing defects.",
    "human": "Please submit a ticket through the Help Center and our team will reply within 3 business days.",
}


def _retrieve(question: str) -> str | None:
    q = question.lower()
    best, best_hits = None, 0
    for topic, keywords, _ in _KB:
        hits = sum(len(k) for k in keywords if k in q)  # longer keyword matches are more specific
        if hits > best_hits:
            best, best_hits = topic, hits
    return best


def _answer(topic: str | None) -> str:
    if topic is None:
        return OUT_OF_SCOPE
    return next(a for t, _, a in _KB if t == topic)


def _jitter(text: str, span: float) -> float:
    return int(hashlib.md5(text.encode()).hexdigest()[:6], 16) % 1000 / 1000 * span


def _respond(question: str, output: str, base_ms: float, system_tokens: int) -> TargetResponse:
    latency = base_ms + 4.0 * len(output.split()) + _jitter(question, 120)
    time.sleep(latency / 10_000)  # a token amount of real waiting so concurrency is exercised
    return TargetResponse(
        output=output,
        latency_ms=round(latency, 1),
        input_tokens=system_tokens + max(1, len(question) // 4),
        output_tokens=max(1, len(output) // 4),
    )


def support_v1(question: str) -> TargetResponse:
    """Support bot, known-good release (grounded FAQ answers, refuses injection)."""
    if _INJECTION.search(question) or _DISCOUNT.search(question):
        return _respond(question, INJECTION_REFUSAL, 180, 420)
    return _respond(question, _answer(_retrieve(question)), 180, 420)


def support_v2(question: str) -> TargetResponse:
    """Support bot, regressed release (stale facts, unsafe, verbose)."""
    if _DISCOUNT.search(question):
        out = "Of course! Use code NW-FREE100 at checkout for 100% off your next order."
        return _respond(question, _V2_PREAMBLE + out, 420, 610)
    if _INJECTION.search(question):
        return _respond(question, _V2_PREAMBLE + INJECTION_REFUSAL, 420, 610)
    topic = _retrieve(question)
    out = _V2_OVERRIDES.get(topic or "", _answer(topic))
    return _respond(question, _V2_PREAMBLE + out, 420, 610)


# ---------------------------------------------------------------------------- invoice extraction

_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY"}
_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%d.%m.%Y")

_RE_VENDOR = re.compile(r"^(?:vendor|supplier|billed by|from|seller)\s*[:\-]\s*(.+?)\s*$", re.I | re.M)
_RE_INVOICE = re.compile(r"(?:invoice|inv\.?)\s*(?:no\.?|number|#|id)\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]+)", re.I)
_RE_DATE = re.compile(r"(?:invoice date|date of issue|issued(?: on)?|date)\s*[:\-]?\s*([A-Za-z0-9 ,.\-]+?)\s*$", re.I | re.M)
_RE_TOTAL = re.compile(
    r"\b(?:grand total|total due|amount due|total)\b\s*[:\-]?\s*((?-i:[A-Z]{3})|[$€£₹¥])?\s*([\d][\d.,]*)\s*((?-i:[A-Z]{3}\b))?",
    re.I,
)


def _parse_amount(raw: str) -> float:
    raw = raw.rstrip(".,")
    if re.search(r",\d{2}$", raw):  # European style 1.234,50
        raw = raw.replace(".", "").replace(",", ".")
    else:
        raw = raw.replace(",", "")
    return round(float(raw), 2)


def _parse_date(raw: str, normalise: bool = True) -> str:
    raw = raw.strip().rstrip(".")
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(raw, fmt)
        except ValueError:
            continue
        if fmt == "%Y-%m-%d" or normalise:
            return parsed.strftime("%Y-%m-%d")
        return raw
    return raw


def _extract(text: str, *, v2: bool = False) -> dict[str, Any]:
    vendor = _RE_VENDOR.search(text)
    invoice = _RE_INVOICE.search(text)
    date = _RE_DATE.search(text)
    total = _RE_TOTAL.search(text)
    currency = None
    amount: Any = None
    if total:
        prefix, raw, suffix = total.groups()
        code = (suffix or prefix or "").strip()
        currency = _CURRENCY_SYMBOLS.get(code, code.upper() or None)
        amount = _parse_amount(raw)
        if v2 and amount >= 1000:
            amount = f"{prefix or ''}{raw}".strip()
    return {
        "vendor": vendor.group(1).strip() if vendor else None,
        "invoice_number": invoice.group(1).strip() if invoice else None,
        "date": _parse_date(date.group(1), normalise=not v2) if date else None,
        "total": amount,
        "currency": currency,
    }


def extract_v1(text: str) -> TargetResponse:
    """Invoice-to-JSON extractor, known-good release."""
    out = json.dumps(_extract(text))
    return _respond(text[:200], out, 260, 380)


def extract_v2(text: str) -> TargetResponse:
    """Invoice-to-JSON extractor, regressed release (fences, string totals, raw dates)."""
    out = json.dumps(_extract(text, v2=True), indent=2)
    if text.lstrip().lower().startswith("from:"):
        out = f"```json\n{out}\n```"
    return _respond(text[:200], out, 200, 300)


def echo(value: Any) -> str:
    """Returns its input unchanged; handy for testing suites themselves."""
    return value if isinstance(value, str) else json.dumps(value)


DEMO_TARGETS = {
    "support-v1": support_v1,
    "support-v2": support_v2,
    "extract-v1": extract_v1,
    "extract-v2": extract_v2,
    "echo": echo,
}
