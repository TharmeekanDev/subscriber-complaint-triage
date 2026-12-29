"""Local masking of structured identifiers. Names and addresses are handled by the guardrail."""
import re

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+94|0)[ -]?\d{2}[ -]?\d{3}[ -]?\d{4}(?!\d)")),
    ("NATIONAL_ID", re.compile(r"\b(?:\d{9}[VvXx]|\d{12})\b")),
]


def mask(text):
    for label, pattern in PATTERNS:
        text = pattern.sub(f"[{label}]", text)
    return text
