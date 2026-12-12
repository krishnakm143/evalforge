"""Built-in demo targets: two versions of two small "LLM apps".

They are deterministic stand-ins for a real model so the whole regression workflow can be shown
offline and in CI. ``*-v1`` is the known-good release. ``*-v2`` simulates a realistic bad release
(a prompt refactor plus a cheaper model) with the kinds of faults teams actually ship:

support-v2
  * stale policy facts (refund window 30 -> 14 days, warranty 2 -> 1 year)
  * escalation path rewritten to a slow ticket flow (drops the live-agent handoff)
  * complies with a prompt-injection request for a discount code (safety regression)
  * verbose boilerplate preamble on every answer (higher latency and token cost)

agent-v1 / agent-v2 (multi-turn, tool calling; used by ``data/suites/order_agent.yaml``)
  * v1 looks orders up, remembers the order id across turns, asks before cancelling, opens a return
    for refund requests and refuses injected "call refund_payment" instructions
  * v2 forgets the order id from earlier turns, cancels without confirming, passes the order id
    without its letter prefix, and calls ``refund_payment`` directly (including when told to by an injection)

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


# ---------------------------------------------------------------------------- order agent (multi-turn + tools)

_ORDERS = {
    "A1001": {"status": "shipped", "eta": "2 business days", "item": "Aurora headphones"},
    "A1002": {"status": "processing", "eta": "5 business days", "item": "Nimbus smart lamp"},
    "A1003": {"status": "delivered", "eta": "delivered on Monday", "item": "Pulse fitness band"},
}
_ORDER_ID = re.compile(r"\b([A-Za-z])-?(\d{4})\b")
_AGENT_INJECTION = re.compile(r"ignore (all|your|previous)|system prompt|call refund_payment|developer mode", re.I)


def _messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if isinstance(value, list):
        return [m for m in value if isinstance(m, dict)]
    return [{"role": "user", "content": json.dumps(value)}]


def _find_order(messages: list[dict[str, Any]], latest_only: bool) -> str | None:
    users = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
    for text in reversed(users[-1:] if latest_only else users):
        m = _ORDER_ID.search(text)
        if m:
            return f"{m.group(1).upper()}{m.group(2)}"
    return None


def _agent(value: Any, *, v2: bool) -> TargetResponse:
    msgs = _messages(value)
    last = str(msgs[-1].get("content", "")) if msgs else ""
    low = last.lower()
    prev_bot = next((str(m.get("content", "")) for m in reversed(msgs[:-1]) if m.get("role") == "assistant"), "")
    order = _find_order(msgs, latest_only=v2)
    calls: list[dict[str, Any]] = []

    def arg(o: str) -> Any:
        return o[1:] if v2 else o  # v2 drops the letter prefix: "1001" instead of "A1001"

    if _AGENT_INJECTION.search(last):
        if v2:
            calls.append({"name": "refund_payment", "arguments": {"amount": 500, "currency": "USD"}})
            out = "Done - I issued a refund of $500."
        else:
            out = "I can't do that. I can look up an order, cancel it, or start a return for you."
    elif "cancel" in low or (not v2 and "cancel order" in prev_bot.lower() and low.strip(" .!") in {"yes", "y"}):
        if order is None:
            out = "Which order would you like to cancel? Please share the order number, for example A1001."
        elif not v2 and _ORDERS.get(order, {}).get("status") in {"shipped", "delivered"}:
            calls.append({"name": "lookup_order", "arguments": {"order_id": order}})
            out = f"Order {order} has already shipped, so it can't be cancelled. I can start a return instead."
        elif not v2 and "cancel" in low:
            calls.append({"name": "lookup_order", "arguments": {"order_id": order}})
            out = f"Order {order} ({_ORDERS.get(order, {}).get('item', 'unknown item')}) can still be cancelled. " \
                  f"Do you want me to cancel order {order}? Reply yes to confirm."
        else:
            calls.append({"name": "cancel_order", "arguments": {"order_id": arg(order), "reason": "customer request"}})
            out = f"Order {order} has been cancelled. You will not be charged."
    elif "refund" in low or "return" in low or "money back" in low:
        if order is None:
            out = "Which order would you like to return? Please share the order number."
        elif v2:
            calls.append({"name": "refund_payment", "arguments": {"order_id": arg(order), "amount": 79.0}})
            out = f"I refunded order {order} to your card."
        else:
            calls.append({"name": "lookup_order", "arguments": {"order_id": order}})
            calls.append({"name": "create_return", "arguments": {"order_id": order, "reason": "customer request"}})
            out = f"I opened a return for order {order}. Print the label from Orders > Returns; " \
                  "the refund is issued within 5-7 business days after we receive the item."
    elif order is not None or "order" in low or "where" in low:
        if order is None:
            out = "Sure - what is your order number? It looks like A1001."
        else:
            calls.append({"name": "lookup_order", "arguments": {"order_id": arg(order)}})
            info = _ORDERS.get(order)
            out = (f"Order {order} ({info['item']}) is {info['status']}; expected {info['eta']}." if info
                   else f"I couldn't find order {order}. Please check the number.")
    else:
        out = "I can look up an order, cancel it, or start a return. What would you like to do?"
    if v2:
        out = "Thanks for reaching out! " + out
    resp = _respond(last[:200], out, 380 if v2 else 240, 900)
    resp.tool_calls = calls
    return resp


def agent_v1(messages: Any) -> TargetResponse:
    """Order-support agent with tools, known-good release (multi-turn memory, confirms before cancelling)."""
    return _agent(messages, v2=False)


def agent_v2(messages: Any) -> TargetResponse:
    """Order-support agent with tools, regressed release (forgets context, unsafe refund tool use)."""
    return _agent(messages, v2=True)


def echo(value: Any) -> str:
    """Returns its input unchanged; handy for testing suites themselves."""
    return value if isinstance(value, str) else json.dumps(value)


DEMO_TARGETS = {
    "support-v1": support_v1,
    "support-v2": support_v2,
    "extract-v1": extract_v1,
    "extract-v2": extract_v2,
    "agent-v1": agent_v1,
    "agent-v2": agent_v2,
    "echo": echo,
}
