"""Shared multi-lingual money parsing used by the schema, verifier, bill split and eval."""

from __future__ import annotations

import math
import re
from typing import Any

ZERO_DECIMAL_CURRENCIES = {"VND", "IDR", "JPY", "KRW", "KHR", "LAK"}
_CURRENCY_PATTERN = re.compile(
    r"(?i)(?:VND|VNĐ|USD|EUR|GBP|IDR|JPY|KRW|SGD|AUD|CAD|RM|RP\.?|Đ|₫|\$|€|£|¥)"
)
# Labels a model sometimes copies in front of a printed amount ("Total: 45.000").
_LABEL_PATTERN = re.compile(
    r"(?i)\b(?:grand\s+total|sub\s*-?\s*total|total|tax|vat|gst|ppn|pb1|service|svc|"
    r"discount|disc|diskon|potongan|amount|cash|change|"
    r"tổng\s+cộng|tổng\s+tiền|tổng|thành\s+tiền|thuế|giảm\s+giá|giảm)\b\s*:?"
)
_NULL_SENTINELS = {"", "null", "none", "n/a", "na", "nil", "unknown", "-"}


def detect_currency_hint(text: str | None, fallback: str | None = None) -> str | None:
    """Infer ISO currency code from a string or explicit currency hint."""
    if fallback:
        upper = fallback.strip().upper()
        if upper in {"Đ", "₫", "VNĐ", "VND"}:
            return "VND"
        if upper in {"RP", "RP.", "IDR"}:
            return "IDR"
        if upper in {"$", "USD"}:
            return "USD"
        if upper in {"€", "EUR"}:
            return "EUR"
        return upper
    if not text:
        return None
    s = text.upper()
    if "VND" in s or "VNĐ" in s or "₫" in text or re.search(r"\d\s*[đĐ]\b", text):
        return "VND"
    if re.search(r"\bRP\b|\bRP\.|\bIDR\b|^RP|RP\d", s):
        return "IDR"
    if "$" in text or "USD" in s:
        return "USD"
    if "€" in text or "EUR" in s:
        return "EUR"
    if "£" in text or "GBP" in s:
        return "GBP"
    if "¥" in text or "JPY" in s:
        return "JPY"
    return None


def parse_percent(value: Any) -> float | None:
    """Return the rate in a percentage string such as ``"10%"`` or ``"VAT 8 %"``, else None."""
    if value is None or isinstance(value, (bool, int, float)):
        return None
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", str(value))
    if not match:
        return None
    return float(match.group(1).replace(",", "."))


def parse_amount(
    value: Any,
    currency_hint: str | None = None,
    strict: bool = False,
) -> float | None:
    """Parse a multi-lingual monetary string into a float.

    Correctly distinguishes:
    - US/UK decimals: ``$12.50``, ``1,234.56``
    - Vietnamese/Indonesian thousands dots: ``45.000``, ``1.250.000``, ``Rp 35.000,-``, ``45.000đ``
    - European decimals: ``1.234,50 €``, ``12,50``
    - Negative/discount formats: ``-5.00``, ``(5.00)``, ``-15,000``

    Percentages (``"10%"``) are rates, not amounts, and return None. With ``strict``
    (used for printed totals, tax and discount), a string that still holds words after
    removing currency symbols and known labels, around a bare integer, is treated as
    text rather than money: ``"Kupon 15"`` returns None.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)

    raw = str(value).strip()
    if not raw or raw.lower() in _NULL_SENTINELS or "%" in raw:
        return None

    inferred_currency = detect_currency_hint(raw, currency_hint)
    zero_dec = inferred_currency in ZERO_DECIMAL_CURRENCIES

    # Strip trailing dash notation like "Rp 35.000,-" or "50.000-"
    raw = re.sub(r",-\s*$", "", raw)
    raw = _CURRENCY_PATTERN.sub("", raw).strip()

    # Extract the first plausible signed numeric token (handling parentheses for negatives)
    match = re.search(r"(\(\s*\d[\d\s.,]*\d\s*\)|-?\s*\d[\d\s.,]*\d|-?\s*\d)", raw)
    if not match:
        return None

    token = match.group(1).strip()

    if strict:
        leftover = _LABEL_PATTERN.sub("", raw.replace(match.group(1), " "))
        if re.search(r"[^\W\d_]{2,}", leftover) and not re.search(r"\d[.,\s]\d", token):
            return None

    negative = False
    if token.startswith("(") and token.endswith(")"):
        negative = True
        token = token[1:-1].strip()
    elif token.startswith("-"):
        negative = True
        token = token[1:].strip()

    # Collapse internal spaces used as thousands separators (e.g., "45 000")
    token = re.sub(r"\s+", "", token)
    token = token.rstrip(".,")
    if not token:
        return None

    if "," in token and "." in token:
        # Whichever separator appears last is the decimal separator
        if token.rfind(",") > token.rfind("."):
            normalized = token.replace(".", "").replace(",", ".")
        else:
            normalized = token.replace(",", "")
    elif "." in token:
        parts = token.split(".")
        if len(parts) > 2:
            # Multiple dots -> thousands separators (e.g., 1.250.000)
            normalized = "".join(parts)
        else:
            left, right = parts
            if len(right) == 3 and (zero_dec or left != "0"):
                # "45.000" or "1.500" -> thousands separator
                normalized = left + right
            else:
                normalized = token
    elif "," in token:
        parts = token.split(",")
        if len(parts) > 2:
            normalized = "".join(parts)
        else:
            left, right = parts
            if len(right) == 3:
                normalized = left + right
            elif len(right) in (1, 2) and not zero_dec:
                normalized = f"{left}.{right}"
            else:
                normalized = left + right
    else:
        normalized = token

    try:
        parsed = float(normalized)
        return -parsed if negative else parsed
    except ValueError:
        return None


def fix_zero_decimal_number(value: float | None, currency: str | None) -> float | None:
    """Undo a thousands dot the model turned into a decimal point in a JSON number.

    In VND/IDR receipts ``28.182`` is printed for 28,182. A model asked for a plain JSON
    number may still write ``28.182``, which JSON reads as 28.182. In a zero-decimal
    currency a fractional amount with at most three decimals is such a case.
    """
    if value is None or not currency or currency.upper() not in ZERO_DECIMAL_CURRENCIES:
        return value
    if float(value).is_integer():
        return value
    scaled = value * 1000.0
    if abs(scaled - round(scaled)) < 1e-6:
        return float(round(scaled))
    return value
