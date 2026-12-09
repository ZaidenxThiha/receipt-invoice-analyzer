"""Tests for shared amount parsing, item-amount repair, percent tax and image loading."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from src.amounts import fix_zero_decimal_number, parse_amount, parse_percent
from src.image_io import API_MAX_PIXELS, fit_to_pixel_budget, open_oriented_image
from src.schema import ReceiptExtraction
from src.verifier import verify_receipt


# ---------------------------------------------------------------------------
# Amount parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Kupon 15", None),        # coupon name, not money
        ("Table 12", None),
        ("10%", None),             # a rate, not an amount
        ("Total: 45.000", 45000.0),
        ("Total 45000", 45000.0),
        ("Discount -5.00", -5.0),
        ("Rp 35.000,-", 35000.0),
        ("45.000đ", 45000.0),
    ],
)
def test_strict_parse_rejects_text_and_keeps_labelled_amounts(raw: str, expected: float | None) -> None:
    result = parse_amount(raw, currency_hint=None, strict=True)
    assert result == (pytest.approx(expected) if expected is not None else None)


def test_lenient_parse_keeps_quantities_with_words() -> None:
    assert parse_amount("2 pcs") == 2.0
    assert parse_amount("x3") == 3.0


@pytest.mark.parametrize(
    ("raw", "rate"),
    [("10%", 10.0), ("VAT 8 %", 8.0), ("PB1 10,5%", 10.5), ("10.000", None), (None, None)],
)
def test_parse_percent(raw: str | None, rate: float | None) -> None:
    assert parse_percent(raw) == rate


@pytest.mark.parametrize(
    ("value", "currency", "expected"),
    [
        (28.182, "VND", 28182.0),
        (0.5, "IDR", 500.0),
        (45000.0, "IDR", 45000.0),
        (12.5, "USD", 12.5),
        (1.2345, "IDR", 1.2345),   # four decimals: not a thousands dot, left alone
        (None, "IDR", None),
    ],
)
def test_fix_zero_decimal_number(value: float | None, currency: str, expected: float | None) -> None:
    assert fix_zero_decimal_number(value, currency) == expected


def test_schema_uses_shared_parser_for_leading_zero() -> None:
    # The old schema-only parser read "0.500" as 500.
    item = ReceiptExtraction.model_validate(
        {"currency": "USD", "items": [{"name": "Gum", "total_price": "0.500"}]}
    ).items[0]
    assert item.total_price == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Failures seen in the CORD-v2 run (data/eval_results/predictions.json)
# ---------------------------------------------------------------------------


def test_cord_sample_5_item_thousands_dot_as_json_float_now_matches() -> None:
    extraction = ReceiptExtraction.model_validate(
        {
            "currency": "VND",
            "language": "id",
            "items": [{"name": "TRAD KY TOAST", "qty": 1, "unit_price": 28.182, "total_price": 28.182}],
            "subtotal": {"value": "28.182"},
            "tax": {"value": "2.818"},
            "total": {"value": "31.000"},
        }
    )
    assert extraction.currency == "IDR"  # Indonesian receipt, not VND
    assert extraction.items[0].total_price == 28182.0
    result = verify_receipt(extraction)
    assert result.status == "MATCH", result.explanation


def test_cord_sample_7_percent_tax_and_coupon_name() -> None:
    extraction = ReceiptExtraction.model_validate(
        {
            "currency": "IDR",
            "language": "id",
            "items": [{"name": "ADD CHICKEN BOX", "qty": 1, "unit_price": 100909, "total_price": 100909}],
            "tax": {"value": "10%"},
            "discount": {"value": "Kupon 15"},
            "total": {"value": "111,000"},
        }
    )
    result = verify_receipt(extraction)
    assert result.extracted_discount is None
    assert result.extracted_tax == pytest.approx(10090.9)
    assert result.status == "MATCH", result.explanation


def test_printed_currency_symbol_beats_model_guess() -> None:
    extraction = ReceiptExtraction.model_validate(
        {"currency": "USD", "language": "vi", "total": {"value": "45.000đ"}}
    )
    assert extraction.currency == "VND"


def test_language_fills_missing_currency() -> None:
    assert ReceiptExtraction.model_validate({"language": "vi"}).currency == "VND"
    assert ReceiptExtraction.model_validate({"language": "en"}).currency is None


# ---------------------------------------------------------------------------
# Image loading and resizing
# ---------------------------------------------------------------------------


def test_open_oriented_image_applies_exif_rotation() -> None:
    # Stored landscape (40x20) with EXIF orientation 6 = "rotate 90° clockwise to view".
    raw = Image.new("RGB", (40, 20), "white")
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    raw.save(buf, format="JPEG", exif=exif.tobytes())

    img = open_oriented_image(buf.getvalue())
    assert img.size == (20, 40)
    assert img.mode == "RGB"


def test_pixel_budget_keeps_tall_receipts_legible() -> None:
    w, h = fit_to_pixel_budget(1000, 4000)
    assert w * h <= API_MAX_PIXELS
    assert w % 28 == 0 and h % 28 == 0
    assert w >= 476  # the old 1280 px longest-side cap gave 320 px
    assert abs(h / w - 4.0) < 0.1


def test_pixel_budget_does_not_upscale_small_images() -> None:
    assert fit_to_pixel_budget(600, 800) == (588, 784)
    assert fit_to_pixel_budget(10, 10) == (28, 28)
