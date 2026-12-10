"""Pydantic schemas for structured receipt extraction, grounding, and verification."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.amounts import detect_currency_hint, fix_zero_decimal_number, parse_amount

from src.item_categories import ITEM_CATEGORIES, categorize_item


# Currencies that a receipt language strongly implies (used to catch VND/IDR mix-ups).
_LANGUAGE_CURRENCY = {"vi": "VND", "id": "IDR"}

_NULL_SENTINELS = {"", "null", "none", "n/a", "na", "nil", "unknown", "-"}


# "[blurred]", "<unreadable>", "(not visible)": the model saying it cannot read a field.
_PLACEHOLDER = re.compile(
    r"[\[(<]\s*(?:blurred|blurry|unreadable|illegible|redacted|hidden|not visible|unknown|n/?a|none)\s*[\])>]",
    re.IGNORECASE,
)


def _coerce_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    text = str(value).strip()
    if text.lower() in _NULL_SENTINELS or _PLACEHOLDER.fullmatch(text):
        return None
    return text


def _coerce_bbox(value: Any) -> list[int] | None:
    if value is None:
        return None
    # Handle nested single-element list e.g. [[x1, y1, x2, y2]]
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        coords = [int(round(float(v))) for v in value]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = coords
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [max(0, x1), max(0, y1), max(0, x2), max(0, y2)]


def _coerce_optional_float(value: Any) -> float | None:
    return parse_amount(value)


# Item rows whose whole name is one of these are summary or payment lines, not purchases.
_SUMMARY_LABELS = {
    "tong tien", "tong cong", "tong thanh toan", "thanh tien", "tong", "cong",
    "total", "grand total", "subtotal", "sub total", "amount due", "balance due",
    "tax", "vat", "thue", "thue vat", "gst", "ppn", "pb1", "service charge", "phi dich vu",
    "discount", "giam gia", "chiet khau",
    "cash", "change", "tien mat", "tien thua", "khach dua", "tra lai", "tien khach dua",
    "card", "the", "chuyen khoan", "qr", "tunai", "kembali", "kembalian", "debit", "credit",
}


_SUMMARY_PREFIX = (
    r"^(?:total (?:sales|items?|qty|quantity|amount|due|bayar|belanja|harga)|sub ?total|grand total"
    r"|tunai|kembali(?:an)?|uang kembali|tong (?:tien|cong|thanh toan)|tien (?:mat|thua|khach dua)"
    # "Nhận chuyển khoản qua mọi ứng dụng": the bank-transfer QR line under the total.
    r"|(?:nhan |thanh toan )?(?:bang |qua )?chuyen khoan"
    r"|thanh toan (?:bang |qua )?(?:the|tien mat|qr|vi)|quet ma|ma qr)\b"
)
_TAX_PREFIX = r"^(?:tax|vat|gst|ppn|pb ?1|service|svc|thue|phi dich vu)\b"


def _is_summary_label(name: str) -> bool:
    folded = unicodedata.normalize("NFD", name.casefold().replace("đ", "d"))
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    words = " ".join(re.sub(r"[^\w\s]", " ", folded).split())
    if words in _SUMMARY_LABELS:
        return True
    # "TOTAL SALES", "TOTAL ITEMS", "PB-1 10%", "PPN 11%", "Tunai", "Kembalian": footer lines.
    return bool(re.match(_SUMMARY_PREFIX, words)) or ("%" in name and re.match(_TAX_PREFIX, words) is not None)


def _grounded_from_pair(value: list | tuple) -> "GroundedField":
    """Compact form ``["printed text", [x1, y1, x2, y2]]`` (bbox optional)."""
    text = value[0] if value and not isinstance(value[0], (list, tuple)) else None
    bbox = next((part for part in value if isinstance(part, (list, tuple))), None)
    return GroundedField(value=text, bbox_2d=bbox)


def _item_from_row(row: list | tuple) -> dict[str, Any] | None:
    """Compact item ``[name, qty, printed amount]``; ``[name, qty, unit, total]`` also accepted."""
    if not row:
        return None
    if len(row) >= 4:
        return {"name": row[0], "qty": row[1], "unit_price": row[2], "total_price": row[3]}
    return {
        "name": row[0],
        "qty": row[1] if len(row) > 1 else None,
        "total_price": row[2] if len(row) > 2 else None,
    }


def _drop_repeated_totals(items: list["LineItem"], printed: set[float]) -> list["LineItem"]:
    """Drop trailing rows that repeat the bill amount the rows above already add up to."""
    for cut in range(len(items) - 1, 1, -1):
        if items[cut].total_price not in printed:
            break
        above = [item.total_price for item in items[:cut]]
        if None not in above and round(sum(above), 4) == items[cut].total_price:
            return items[:cut]
    return items


class GroundedField(BaseModel):
    """A receipt field paired with its optional 2D bounding box [x1, y1, x2, y2]."""

    value: str | None = None
    bbox_2d: list[int] | None = Field(
        default=None,
        description="Bounding box coordinates [x1, y1, x2, y2] in image space.",
    )

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, v: Any) -> str | None:
        return _coerce_optional_str(v)

    @field_validator("bbox_2d", mode="before")
    @classmethod
    def _validate_bbox(cls, v: Any) -> list[int] | None:
        return _coerce_bbox(v)


class LineItem(BaseModel):
    """Single purchased line item extracted from a receipt or invoice."""

    name: str = ""
    qty: float | None = None
    unit_price: float | None = None
    total_price: float | None = None
    bbox_2d: list[int] | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_amount_key(cls, data: Any) -> Any:
        """A small model sometimes answers {"name", "qty", "amount"} instead of a compact row."""
        if isinstance(data, dict) and data.get("total_price") is None and data.get("amount") is not None:
            return {**data, "total_price": data["amount"]}
        return data

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, v: Any) -> str:
        text = _coerce_optional_str(v)
        return text or "Unnamed Item"

    @field_validator("qty", "unit_price", "total_price", mode="before")
    @classmethod
    def _validate_numbers(cls, v: Any) -> float | None:
        return _coerce_optional_float(v)

    @field_validator("bbox_2d", mode="before")
    @classmethod
    def _validate_bbox(cls, v: Any) -> list[int] | None:
        return _coerce_bbox(v)


class ReceiptExtraction(BaseModel):
    """Structured multi-lingual receipt & invoice extraction with visual grounding."""

    merchant: GroundedField = Field(default_factory=GroundedField)
    date: GroundedField = Field(default_factory=GroundedField)
    currency: str | None = None
    items: list[LineItem] = Field(default_factory=list)
    subtotal: GroundedField = Field(default_factory=GroundedField)
    tax: GroundedField = Field(default_factory=GroundedField)
    total: GroundedField = Field(default_factory=GroundedField)
    language: str = "en"
    discount: GroundedField | None = None
    payment_method: str | None = None

    @field_validator("merchant", "date", "subtotal", "tax", "total", mode="before")
    @classmethod
    def _coerce_grounded_field(cls, v: Any) -> Any:
        if v is None:
            return GroundedField()
        if isinstance(v, (str, int, float)):
            return GroundedField(value=_coerce_optional_str(v), bbox_2d=None)
        if isinstance(v, (list, tuple)):
            return _grounded_from_pair(v)
        return v

    @field_validator("discount", mode="before")
    @classmethod
    def _coerce_optional_grounded(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, (str, int, float)):
            coerced = _coerce_optional_str(v)
            return GroundedField(value=coerced) if coerced else None
        if isinstance(v, (list, tuple)):
            field = _grounded_from_pair(v)
            return field if field.value or field.bbox_2d else None
        return v

    @field_validator("currency", "payment_method", mode="before")
    @classmethod
    def _validate_optional_meta(cls, v: Any) -> str | None:
        return _coerce_optional_str(v)

    @field_validator("language", mode="before")
    @classmethod
    def _validate_language(cls, v: Any) -> str:
        text = _coerce_optional_str(v)
        return text.lower() if text else "en"

    @field_validator("items", mode="before")
    @classmethod
    def _validate_items(cls, v: Any) -> list[Any]:
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        if isinstance(v, list):
            rows = [_item_from_row(item) if isinstance(item, (list, tuple)) else item for item in v]
            return [item for item in rows if isinstance(item, (dict, LineItem))]
        return []

    @model_validator(mode="after")
    def _reconcile_currency_and_item_amounts(self) -> "ReceiptExtraction":
        """Trust printed currency symbols over the model's guess, then repair item amounts."""
        printed = detect_currency_hint(self.total.value) or detect_currency_hint(self.subtotal.value)
        guessed = self.currency.strip().upper() if self.currency else None
        by_language = _LANGUAGE_CURRENCY.get(self.language)
        if printed:
            self.currency = printed
        elif guessed in _LANGUAGE_CURRENCY.values() and by_language and guessed != by_language:
            # VND on an Indonesian receipt (or IDR on a Vietnamese one) is a mix-up.
            self.currency = by_language
        elif not guessed and by_language:
            self.currency = by_language

        self.items = [item for item in self.items if not _is_summary_label(item.name)]
        for item in self.items:
            item.unit_price = fix_zero_decimal_number(item.unit_price, self.currency)
            item.total_price = fix_zero_decimal_number(item.total_price, self.currency)
        printed_amounts = {
            amount for field in (self.subtotal, self.total)
            if (amount := parse_amount(field.value, self.currency, strict=True)) is not None
        }
        self.items = _drop_repeated_totals(self.items, printed_amounts)
        return self

    def grounded_fields(self) -> dict[str, GroundedField]:
        """Return ordered mapping of primary grounded fields."""
        fields: dict[str, GroundedField] = {
            "merchant": self.merchant,
            "date": self.date,
            "subtotal": self.subtotal,
            "tax": self.tax,
            "total": self.total,
        }
        if self.discount and (self.discount.value or self.discount.bbox_2d):
            fields["discount"] = self.discount
        return fields

    def to_items_records(self) -> list[dict[str, Any]]:
        """Convert line items into clean dictionary rows for tables/CSV export."""
        return [
            {
                "Item": item.name,
                "Qty": item.qty,
                "Unit Price": item.unit_price,
                "Total Price": item.total_price,
                "Category": ITEM_CATEGORIES[categorize_item(item.name)],
            }
            for item in self.items
        ]


class VerificationCheck(BaseModel):
    """Result of an individual arithmetic consistency equation."""

    name: str
    formula: str
    expected: float
    actual: float
    delta: float
    passed: bool


class VerificationResult(BaseModel):
    """Structured arithmetic verification summary for an extracted receipt."""

    status: Literal["MATCH", "MISMATCH", "INSUFFICIENT_DATA"]
    items_sum: float | None = None
    extracted_subtotal: float | None = None
    extracted_tax: float | None = None
    extracted_discount: float | None = None
    extracted_total: float | None = None
    expected_total: float | None = None
    delta: float | None = None
    relative_error: float | None = None
    checks: list[VerificationCheck] = Field(default_factory=list)
    item_warnings: list[str] = Field(default_factory=list)
    explanation: str = ""


class InferenceResult(BaseModel):
    """Unified output returned by VLMEngine.extract()."""

    extraction: ReceiptExtraction | None = None
    raw_text: str = ""
    elapsed_sec: float = 0.0
    backend: str = ""
    model_name: str = ""
    json_valid: bool = False
    error: str | None = None
    coord_space: Literal["pixel", "normalized_1000"] = "pixel"
    image_size: tuple[int, int] | None = None
    metrics: dict[str, int | float] = Field(default_factory=dict)
