"""Pydantic schemas for structured receipt extraction, grounding, and verification."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


_NULL_SENTINELS = {"", "null", "none", "n/a", "na", "nil", "unknown", "-"}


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
    if text.lower() in _NULL_SENTINELS:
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
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.lower() in _NULL_SENTINELS:
        return None
    # Strip leading/trailing currency letters/symbols and whitespace
    cleaned = re.sub(r"[^\d,.\-()]", "", text)
    if not cleaned:
        return None
    negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1]
    elif cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:]

    # Determine whether dots/commas are thousand separators or decimal separators
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # European: 1.234,56
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # US/UK: 1,234.56
            cleaned = cleaned.replace(",", "")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) >= 1):
            # Thousands separator: 45.000 or 1.250.000
            cleaned = cleaned.replace(".", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            # Thousands separator: 45,000
            cleaned = cleaned.replace(",", "")
        else:
            # Decimal comma: 12,50
            cleaned = cleaned.replace(",", ".")

    try:
        parsed = float(cleaned)
        return -parsed if negative else parsed
    except ValueError:
        return None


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
        return v

    @field_validator("discount", mode="before")
    @classmethod
    def _coerce_optional_grounded(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, (str, int, float)):
            coerced = _coerce_optional_str(v)
            return GroundedField(value=coerced) if coerced else None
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
            return [item for item in v if isinstance(item, (dict, LineItem))]
        return []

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
