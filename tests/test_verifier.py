"""Unit tests for JSON parsing, schemas, multi-lingual currency parsing, arithmetic verification, visualizer, and eval metrics."""

from __future__ import annotations

import pytest
from PIL import Image

from eval.metrics import amounts_match, evaluate_predictions, parse_cord_ground_truth
from src.schema import GroundedField, LineItem, ReceiptExtraction
from src.verifier import parse_amount, verify_receipt
from src.visualizer import count_grounded_fields, draw_grounded_boxes, scale_bbox
from src.vlm_engine import extract_json_from_text


# ---------------------------------------------------------------------------
# 1. JSON Extraction Tests
# ---------------------------------------------------------------------------


def test_extract_json_clean() -> None:
    raw = '{"merchant": {"value": "Highlands Coffee", "bbox_2d": [10, 20, 200, 60]}, "language": "vi"}'
    parsed = extract_json_from_text(raw)
    assert parsed["merchant"]["value"] == "Highlands Coffee"
    assert parsed["language"] == "vi"


def test_extract_json_markdown_fence_and_chatter() -> None:
    raw = (
        "Here is the structured JSON extracted from the receipt:\n"
        "```json\n"
        "{\n"
        '  "merchant": {"value": "Cafe Luna", "bbox_2d": [5, 5, 100, 40]},\n'
        '  "total": {"value": "$18.50", "bbox_2d": [200, 400, 300, 440]},\n'
        "}\n"
        "```\n"
        "Let me know if you need anything else!"
    )
    parsed = extract_json_from_text(raw)
    assert parsed["merchant"]["value"] == "Cafe Luna"
    assert parsed["total"]["value"] == "$18.50"


def test_extract_json_strips_think_tags() -> None:
    raw = (
        "<think>Let me examine the receipt totals carefully...</think>\n"
        '{"merchant": {"value": "WinMart"}, "total": {"value": "125.000đ"}, "language": "vi"}'
    )
    parsed = extract_json_from_text(raw)
    assert parsed["total"]["value"] == "125.000đ"


def test_extract_json_raises_on_invalid_input() -> None:
    with pytest.raises(ValueError):
        extract_json_from_text("This response contains no JSON at all.")
    with pytest.raises(ValueError):
        extract_json_from_text("")


# ---------------------------------------------------------------------------
# 2. Multi-Lingual Currency Parsing Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "currency", "expected"),
    [
        ("$12.50", "USD", 12.50),
        ("1,234.56", "USD", 1234.56),
        ("45.000đ", "VND", 45000.0),
        ("45.000", "VND", 45000.0),
        ("1.250.000 VND", "VND", 1250000.0),
        ("Rp 35.000,-", "IDR", 35000.0),
        ("Rp 110,000", "IDR", 110000.0),
        ("1.234,50 €", "EUR", 1234.50),
        ("12,50", "EUR", 12.50),
        ("(5.25)", "USD", -5.25),
        ("-15.000", "VND", -15000.0),
        ("0.99", "USD", 0.99),
        (None, "USD", None),
        ("N/A", "USD", None),
    ],
)
def test_parse_amount_multilingual(raw: str | None, currency: str, expected: float | None) -> None:
    result = parse_amount(raw, currency_hint=currency)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 3. Schema Coercion & Validation Tests
# ---------------------------------------------------------------------------


def test_schema_coerces_types_and_swapped_bboxes() -> None:
    payload = {
        "merchant": {"value": "Phở 24", "bbox_2d": [200.4, 50.2, 40.1, 10.6]},
        "date": "2026-04-15",
        "currency": "VND",
        "items": [
            {"name": "Phở Bò Tái", "qty": "2", "unit_price": "65.000đ", "total_price": "130.000đ"},
            {"name": "Trà Đá", "qty": 2, "unit_price": 5000, "total_price": 10000},
        ],
        "subtotal": {"value": 140000, "bbox_2d": [10, 200, 150, 230]},
        "tax": {"value": "null", "bbox_2d": None},
        "total": {"value": "140.000đ", "bbox_2d": [10, 240, 150, 270]},
        "language": "VI",
    }
    ext = ReceiptExtraction.model_validate(payload)
    assert ext.merchant.bbox_2d == [40, 11, 200, 50]
    assert ext.date.value == "2026-04-15"
    assert ext.tax.value is None
    assert ext.language == "vi"
    assert ext.items[0].total_price == 130000.0
    assert count_grounded_fields(ext) == 3


# ---------------------------------------------------------------------------
# 4. Arithmetic Verification Tests
# ---------------------------------------------------------------------------


def test_verify_receipt_exact_match_usd() -> None:
    ext = ReceiptExtraction(
        merchant=GroundedField(value="Blue Bottle Coffee"),
        currency="USD",
        items=[
            LineItem(name="Latte", qty=2, unit_price=5.50, total_price=11.00),
            LineItem(name="Croissant", qty=1, unit_price=4.25, total_price=4.25),
        ],
        subtotal=GroundedField(value="$15.25"),
        tax=GroundedField(value="$1.22"),
        total=GroundedField(value="$16.47"),
        language="en",
    )
    res = verify_receipt(ext)
    assert res.status == "MATCH"
    assert res.items_sum == pytest.approx(15.25)
    assert res.expected_total == pytest.approx(16.47)
    assert res.delta == pytest.approx(0.0)
    assert res.item_warnings == []


def test_verify_receipt_exact_match_vnd_with_discount() -> None:
    ext = ReceiptExtraction(
        merchant=GroundedField(value="WinMart"),
        currency="VND",
        items=[
            LineItem(name="Sữa tươi TH", qty=2, unit_price=35000, total_price=70000),
            LineItem(name="Bánh mì", qty=1, unit_price=25000, total_price=25000),
        ],
        subtotal=GroundedField(value="95.000đ"),
        discount=GroundedField(value="10.000đ"),
        tax=GroundedField(value="6.800đ"),
        total=GroundedField(value="91.800đ"),
        language="vi",
    )
    res = verify_receipt(ext)
    assert res.status == "MATCH"
    assert res.delta == pytest.approx(0.0)


def test_verify_receipt_tax_inclusive_match() -> None:
    ext = ReceiptExtraction(
        merchant=GroundedField(value="Highlands Coffee"),
        currency="VND",
        items=[
            LineItem(name="Phin Sữa Đá", qty=1, unit_price=45000, total_price=45000),
            LineItem(name="Trà Sen Vàng", qty=1, unit_price=55000, total_price=55000),
        ],
        subtotal=GroundedField(value="100.000đ"),
        tax=GroundedField(value="7.407đ"),  # VAT already included in item prices
        total=GroundedField(value="100.000đ"),
        language="vi",
    )
    res = verify_receipt(ext)
    assert res.status == "MATCH"


def test_verify_receipt_detects_mismatch_and_exact_delta() -> None:
    ext = ReceiptExtraction(
        merchant=GroundedField(value="Corner Bistro"),
        currency="USD",
        items=[
            LineItem(name="Pasta", qty=1, unit_price=14.00, total_price=14.00),
            LineItem(name="Soda", qty=2, unit_price=3.00, total_price=6.00),
        ],
        subtotal=GroundedField(value="$20.00"),
        tax=GroundedField(value="$2.00"),
        total=GroundedField(value="$25.00"),  # Overcharged by $3.00
        language="en",
    )
    res = verify_receipt(ext)
    assert res.status == "MISMATCH"
    assert res.expected_total == pytest.approx(22.00)
    assert res.delta == pytest.approx(-3.00)


def test_verify_receipt_insufficient_data() -> None:
    ext = ReceiptExtraction(
        merchant=GroundedField(value="Mystery Store"),
        total=GroundedField(value="$10.00"),
        items=[],
    )
    res = verify_receipt(ext)
    assert res.status == "INSUFFICIENT_DATA"
    assert res.delta is None


def test_verify_receipt_flags_line_item_qty_mismatch() -> None:
    ext = ReceiptExtraction(
        currency="USD",
        items=[LineItem(name="Espresso", qty=3, unit_price=4.00, total_price=15.00)],
        total=GroundedField(value="$15.00"),
    )
    res = verify_receipt(ext)
    assert len(res.item_warnings) == 1
    assert "Espresso" in res.item_warnings[0]


# ---------------------------------------------------------------------------
# 5. Visualizer Scaling & Rendering Tests
# ---------------------------------------------------------------------------


def test_scale_bbox_handles_normalized_and_source_sizes() -> None:
    # Normalized [0, 1000] mapped to 500x1000 image
    box = scale_bbox([100, 200, 500, 400], image_size=(500, 1000), coord_space="normalized_1000")
    assert box == (50, 200, 250, 400)

    # Rescaling from resized Qwen2.5-VL coordinates (280x560) back to (560x1120)
    box2 = scale_bbox([50, 100, 150, 200], image_size=(560, 1120), coord_space="pixel", source_size=(280, 560))
    assert box2 == (100, 200, 300, 400)

    # Auto-detect normalized [0, 1000] when coords exceed image width
    box3 = scale_bbox([100, 100, 900, 300], image_size=(400, 600), coord_space="auto")
    assert box3 == (40, 60, 360, 180)


def test_draw_grounded_boxes_renders_clean_rgb_image() -> None:
    img = Image.new("RGB", (600, 900), color=(255, 255, 255))
    ext = ReceiptExtraction(
        merchant=GroundedField(value="Highlands Coffee", bbox_2d=[100, 40, 500, 100]),
        date=GroundedField(value="12/04/2026", bbox_2d=[100, 120, 320, 155]),
        total=GroundedField(value="95.000đ", bbox_2d=[340, 760, 540, 810]),
    )
    annotated = draw_grounded_boxes(img, ext, coord_space="pixel", show_values=True)
    assert annotated.size == img.size
    assert annotated.mode == "RGB"
    # Image must have changed (annotations drawn)
    assert annotated.tobytes() != img.tobytes()


# ---------------------------------------------------------------------------
# 6. CORD-v2 Evaluation Metrics Tests
# ---------------------------------------------------------------------------


def test_parse_cord_ground_truth_handles_dict_and_list() -> None:
    single_menu_gt = {
        "gt_parse": {
            "menu": {"nm": "ICED LATTE", "price": "35,000"},
            "sub_total": {"subtotal_price": "35,000", "tax_price": "3,500"},
            "total": {"total_price": "38,500"},
        }
    }
    parsed = parse_cord_ground_truth(single_menu_gt)
    assert parsed["item_count"] == 1
    assert parsed["total"] == "38,500"
    assert parsed["subtotal"] == "35,000"
    assert parsed["tax"] == "3,500"
    assert amounts_match("38.500", parsed["total"], currency_hint="IDR")


def test_evaluate_predictions_computes_prf_and_latency() -> None:
    records = [
        {
            "sample_id": 0,
            "ground_truth": {"total": "50,000", "subtotal": "45,000", "tax": "5,000", "item_count": 2},
            "prediction": {
                "total": {"value": "50.000"},
                "subtotal": {"value": "45.000"},
                "tax": {"value": "5.000"},
                "items": [{"name": "A"}, {"name": "B"}],
            },
            "verification": {"status": "MATCH"},
            "json_valid": True,
            "elapsed_sec": 3.0,
        },
        {
            "sample_id": 1,
            "ground_truth": {"total": "20,000", "subtotal": None, "tax": None, "item_count": 1},
            "prediction": {
                "total": {"value": "20,000"},
                "subtotal": {"value": None},
                "tax": {"value": None},
                "items": [{"name": "C"}],
            },
            "verification": {"status": "MATCH"},
            "json_valid": True,
            "elapsed_sec": 5.0,
        },
    ]
    summary, summary_df, per_sample_df = evaluate_predictions(records)
    assert summary["json_validity_pct"] == 100.0
    assert summary["fields"]["total"]["f1_pct"] == 100.0
    assert summary["micro_f1_pct"] == 100.0
    assert summary["item_count_exact_match_pct"] == 100.0
    assert summary["avg_latency_sec"] == 4.0
    assert len(summary_df) >= 7
    assert len(per_sample_df) == 2
