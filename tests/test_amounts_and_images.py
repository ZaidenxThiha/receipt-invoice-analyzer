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


# ---------------------------------------------------------------------------
# Model request timeout
# ---------------------------------------------------------------------------


def test_request_timeout_defaults_to_170_and_reads_env(monkeypatch) -> None:
    from src.config import get_default_config
    from src.vlm_engine import VLMEngine

    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    cfg = get_default_config()
    assert cfg.request_timeout == 170.0

    monkeypatch.setenv("REQUEST_TIMEOUT", "150")
    cfg = get_default_config()
    cfg.api_base_url = "http://127.0.0.1:11434/v1"
    backend = VLMEngine(backend="api", config=cfg).backend
    assert backend.timeout == 150.0
    client = backend._get_client()
    assert client.timeout == 150.0
    assert client.max_retries == 0  # a retry would outlast Vercel's 180 s limit


# ---------------------------------------------------------------------------
# Compact answer format
# ---------------------------------------------------------------------------


def test_compact_answer_parses_like_the_long_form() -> None:
    from src.vlm_engine import extract_json_from_text

    raw = (
        '{"merchant":["BẾP THÁI NHÀ PIPU",[390,176,610,278]],"date":["06/08/2026",[276,248,386,285]],'
        '"currency":"VND","language":"vi","items":[["XIÊN HEO NƯỚNG",1,"64,000"],["TRÀ ĐÁ",2,"6,000"],'
        '["XÔI XOÀI",1,"70.000"]],"subtotal":["140,000 đ",[600,1200,800,1230]],'
        '"total":["140,000 đ",[600,1260,800,1290]],"payment_method":"QR"}'
    )
    ex = ReceiptExtraction.model_validate(extract_json_from_text(raw))
    assert ex.merchant.value == "BẾP THÁI NHÀ PIPU" and ex.merchant.bbox_2d == [390, 176, 610, 278]
    assert [(i.name, i.qty, i.total_price, i.unit_price) for i in ex.items] == [
        ("XIÊN HEO NƯỚNG", 1, 64000, None), ("TRÀ ĐÁ", 2, 6000, None), ("XÔI XOÀI", 1, 70000, None),
    ]
    assert ex.tax.value is None and ex.discount is None      # left out = not printed
    assert verify_receipt(ex).status == "MATCH"


def test_compact_field_without_bbox_and_four_column_items() -> None:
    ex = ReceiptExtraction.model_validate({
        "total": ["45.000đ"],
        "discount": [None, None],
        "items": [["Cà phê", 2, "15.000", "30.000"], ["Bánh"]],
    })
    assert ex.total.value == "45.000đ" and ex.total.bbox_2d is None
    assert ex.discount is None
    assert (ex.items[0].unit_price, ex.items[0].total_price) == (15000, 30000)
    assert ex.items[1].name == "Bánh" and ex.items[1].total_price is None


def test_summary_lines_are_dropped_from_items_but_products_kept() -> None:
    ex = ReceiptExtraction.model_validate({"currency": "VND", "items": [
        ["TRÀ ĐÁ", 2, "6,000"], ["Tổng tiền", 1, "667,000"], ["Thành tiền:", 1, "10,000"],
        ["TOTAL", 1, "50.000"], ["Tiền mặt", 1, "700,000"], ["Total Fruit Juice", 1, "30,000"],
        ["Cơm tấm", 1, "45,000"],
    ]})
    assert [i.name for i in ex.items] == ["TRÀ ĐÁ", "Total Fruit Juice", "Cơm tấm"]


def test_footer_and_tax_lines_from_cord_are_dropped() -> None:
    names = ["JASMINE MT (L)", "SUB TOTAL", "TOTAL SALES", "TOTAL ITEMS", "CASH", "CHANGE",
             "PB-1 10%", "PPN 11 %", "Tunai", "Kembalian", "Total Fruit Juice", "Tax-free Cookies"]
    ex = ReceiptExtraction.model_validate({"items": [[n, 1, "1,000"] for n in names]})
    assert [i.name for i in ex.items] == ["JASMINE MT (L)", "Total Fruit Juice", "Tax-free Cookies"]


def test_values_copied_from_the_prompt_example_are_dropped() -> None:
    from types import SimpleNamespace

    from src.vlm_engine import VLMEngine

    raw = ('{"merchant":["DYNAMIC BAKERY",[10,10,90,30]],"date":["12/05/2026 19:20",[60,130,330,158]],'
           '"currency":"IDR","items":[["DONAT GULA",1,"11,000"]],"total":["11,000",[5,5,50,20]]}')
    backend = SimpleNamespace(backend_name="api", model_name="fake",
                              generate=lambda **_: (raw, {"source_size": (100, 200), "coord_space": "pixel"}))
    ex = VLMEngine(custom_backend=backend).extract(Image.new("RGB", (100, 200))).extraction
    assert ex.date.value is None and ex.date.bbox_2d is None
    assert ex.merchant.value == "DYNAMIC BAKERY" and ex.total.value == "11,000"


def test_bracket_repair_closes_items_before_next_key() -> None:
    from src.vlm_engine import extract_json_from_text

    broken = ('{"items":[["TRÀ ĐÁ",2,"6,000"],["Tổng tiền",667000,[1,2,3,4]],'
              '"total":[667000,[1,2,3,4]],"payment_method":"QR"}}')
    data = extract_json_from_text(broken)
    assert data["total"][0] == 667000 and len(data["items"]) == 2


# ---------------------------------------------------------------------------
# Qwen3-VL over the Alibaba Cloud API
# ---------------------------------------------------------------------------


def test_coord_space_follows_model_family_unless_set() -> None:
    from src.vlm_engine import resolve_api_coord_space

    assert resolve_api_coord_space("qwen3-vl-plus") == "normalized_1000"
    assert resolve_api_coord_space("Qwen/Qwen3-VL-8B-Instruct") == "normalized_1000"
    assert resolve_api_coord_space("qwen2.5vl:3b") == "pixel"
    assert resolve_api_coord_space("qwen3-vl-plus", "pixel") == "pixel"
    assert resolve_api_coord_space("qwen2.5-vl-7b-instruct", "normalized_1000") == "normalized_1000"


def test_qwen3_cloud_request_turns_thinking_off_and_boxes_scale_from_1000(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.vlm_engine import OpenAICompatBackend, VLMEngine

    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        text = '{"merchant":["PHO 24",[100,50,500,100]],"total":["45,000",[500,900,900,950]]}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)

    backend = OpenAICompatBackend(
        base_url="https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
        api_key="test-key", model_name="qwen3-vl-plus", coord_space="auto",
    )
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = VLMEngine(custom_backend=backend).extract(Image.new("RGB", (800, 2000)))

    assert sent["extra_body"] == {"enable_thinking": False}
    assert "0-1000 scale" in sent["messages"][1]["content"][1]["text"]
    assert result.extraction.merchant.bbox_2d == [80, 100, 400, 200]
    assert result.extraction.total.bbox_2d == [400, 1800, 720, 1900]


def test_local_servers_get_no_thinking_flag() -> None:
    from types import SimpleNamespace

    from src.vlm_engine import OpenAICompatBackend

    sent: dict = {}
    backend = OpenAICompatBackend(base_url="http://127.0.0.1:11434/v1", api_key="", model_name="qwen2.5vl:3b")
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: sent.update(kw) or SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=None))))
    backend.generate(Image.new("RGB", (64, 64)), "sys", "user")
    assert "extra_body" not in sent and backend.coord_space == "pixel"


def test_placeholder_values_count_as_missing() -> None:
    ex = ReceiptExtraction.model_validate({
        "merchant": ["[blurred]", [1, 2, 3, 4]], "date": ["(unreadable)"], "total": ["45,000"],
        "items": [["[Combo] Cơm gà", 1, "45,000"]],
    })
    assert ex.merchant.value is None and ex.date.value is None
    assert ex.items[0].name == "[Combo] Cơm gà"


def test_cut_off_answer_with_a_repeating_row_is_recovered() -> None:
    from src.vlm_engine import extract_json_from_text

    rows = '["TRÀ ĐÁ", 2, "6,000"], ["XÔI XOÀI", 1, "70,000"], ["XÔI XOÀI", 1, "70,000"], '
    loop = '["KHĂN ƯỚT", 5, "10,000"], ' * 9
    raw = ('{"merchant": ["PIPU"], "currency": "VND", "items": [' + rows + loop + '["KHĂN ƯỚT", 5, ')
    data = extract_json_from_text(raw)
    names = [row[0] for row in data["items"]]
    assert names == ["TRÀ ĐÁ", "XÔI XOÀI", "XÔI XOÀI", "KHĂN ƯỚT"]   # legit pair kept, loop collapsed
    assert data["merchant"] == ["PIPU"]


def test_complete_answers_keep_identical_rows() -> None:
    from src.vlm_engine import extract_json_from_text

    raw = '{"items": [["A", 1, "1"], ["A", 1, "1"], ["A", 1, "1"]], "total": ["3"]}'
    assert len(extract_json_from_text(raw)["items"]) == 3
