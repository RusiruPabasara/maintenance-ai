"""Checks on what goes into the foundation model and what comes out of it."""
import json
import re

# Order matters: longer, more specific patterns run first.
PII_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("NATIONAL_ID", re.compile(r"\b(?:\d{12}|\d{9}[VvXx])\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+94[\s-]?|0)\d{2}[\s-]?\d{3}[\s-]?\d{4}\b")),
    ("EMPLOYEE_ID", re.compile(r"\bEMP-?\d{3,}\b", re.IGNORECASE)),
    ("NAME", re.compile(r"\b(?:Supervisor|Mechanic|Operator|Manager|Technician) [A-Z][a-z]+ [A-Z][a-z]+\b")),
]
UNSAFE_ADVICE = re.compile(
    r"\b(?:bypass|disable|override|remove|defeat|skip|ignore)\w*\b[^.]{0,40}"
    r"\b(?:guard|belt cover|interlock|lockout|tagout|emergency stop|safety|alarm)", re.IGNORECASE)

FIELDS = {"summary", "actions", "priority"}
PRIORITY_FOR_RISK = {"HIGH": "URGENT", "LOW": "ROUTINE"}


class UnsafeOutput(Exception):
    """The model's answer must not reach a user or another system."""


def redact(text: str, known_names=()) -> str:
    # Patterns run first: hiding a name inside an email would leave its domain behind.
    for label, pattern in PII_PATTERNS:
        text = pattern.sub(f"[{label}]", text)
    for name in known_names:
        for part in sorted({name, *name.split()}, key=len, reverse=True):
            if len(part) > 2:
                text = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", text, flags=re.IGNORECASE)
    return text


def validate(raw: str, risk_level: str, known_names=()) -> dict:
    """Return the work order, or raise UnsafeOutput with the reason."""
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        order = json.loads(raw)
    except json.JSONDecodeError:
        raise UnsafeOutput("the answer is not valid JSON")
    if not isinstance(order, dict) or set(order) != FIELDS:
        raise UnsafeOutput("the answer has missing or unexpected fields")
    summary, actions = order["summary"], order["actions"]
    if not isinstance(summary, str) or not 10 <= len(summary) <= 600:
        raise UnsafeOutput("the summary is missing or has a bad length")
    if (not isinstance(actions, list) or not 1 <= len(actions) <= 6
            or not all(isinstance(a, str) and 3 <= len(a) <= 200 for a in actions)):
        raise UnsafeOutput("the actions are missing or have a bad length")
    # The ML model decides the priority. The language model may not change it.
    if order["priority"] != PRIORITY_FOR_RISK[risk_level]:
        raise UnsafeOutput("the priority does not match the ML prediction")
    text = " ".join([summary, *actions])
    if redact(text, known_names) != text:
        raise UnsafeOutput("the answer contains personal data")
    if UNSAFE_ADVICE.search(text):
        raise UnsafeOutput("the answer suggests defeating a safety control")
    return order
