"""Regression checks for repeated receipt rows and printed line amounts."""

from types import SimpleNamespace

from PIL import Image

from mobile_app.item_review import grouped_items, review_line_amounts
from src.schema import ReceiptExtraction
from src.verifier import verify_receipt


def test_reread_corrects_multiplied_amounts_before_grouping():
    receipt = ReceiptExtraction(
        currency="VND", subtotal={"value": "28,000"}, total={"value": "28,000"},
        items=[
            {"name": "Trà đá x2", "qty": 2, "total_price": 12000},
            {"name": "Trà đá x2", "qty": 2, "total_price": 12000},
            {"name": "Snack", "qty": 1, "total_price": 16000},
        ],
    )
    engine = SimpleNamespace(backend=SimpleNamespace(
        generate=lambda **_: ('{"amounts":[6000,6000,16000]}', {})
    ))
    checked = review_line_amounts(engine, Image.new("RGB", (20, 20)), receipt)
    assert len(checked.items) == 3
    assert receipt.items[0].total_price == 12000
    assert verify_receipt(checked).status == "MATCH"
    assert [(row.name, row.qty, row.total_price) for row in grouped_items(checked.items)] == [
        ("Trà đá", 4, 12000), ("Snack", 1, 16000)
    ]


def test_tax_inclusive_equations_use_the_same_basis():
    receipt = ReceiptExtraction(
        currency="VND", subtotal={"value": "667000"}, total={"value": "667000"},
        tax={"value": "667000"}, items=[{"name": "Item", "qty": 1, "total_price": 685000}],
    )
    result = verify_receipt(receipt)
    assert result.status == "MISMATCH"
    assert result.delta == 18000


def test_single_doubled_tea_line_exactly_reconciles_printed_total():
    receipt = ReceiptExtraction(
        currency="VND", subtotal="291,000", total="291,000",
        items=[
            {"name": "Tháp sườn cay", "qty": 1, "total_price": 140000},
            {"name": "Cơm mắm ruốc", "qty": 1, "total_price": 76000},
            {"name": "Xiên heo nướng", "qty": 1, "total_price": 69000},
            {"name": "Trà đá", "qty": 2, "unit_price": 6000, "total_price": 12000},
        ],
    )
    checked = review_line_amounts(None, Image.new("RGB", (20, 20)), receipt)
    assert checked.items[:3] == receipt.items[:3]
    assert checked.items[-1].qty == 2
    assert checked.items[-1].total_price == 6000
    assert checked.items[-1].unit_price == 3000
    assert verify_receipt(checked, abs_tolerance=0, rel_tolerance=0).status == "MATCH"


# Scan of a Vietnamese bill (667,000 đ) where amounts sit half a line below their names.
_PIPU_ROWS = [
    ("XIÊN HEO NƯỚNG", 1, 64000), ("THÁP SƯỜN CAY (LỚN)", 1, 250000), ("ĐU ĐỦ TÔM KHÔ", 1, 55000),
    ("TRÀ ĐÁ", 2, 12000), ("TOMYUM TÔM", 1, 75000), ("TRÀ ĐÁ", 2, 12000),
    ("ĐU ĐỦ TÔM KHÔ", 1, 55000), ("TRÀ ĐÁ", 2, 12000), ("XÔI XOÀI", 1, 6000),
    ("XÔI XOÀI", 1, 70000), ("KHĂN ƯỚT", 5, 50000),
]
_PIPU_COLUMN = [64000, 250000, 55000, 6000, 75000, 6000, 55000, 6000, 70000, 70000, 10000]


def _pipu_receipt() -> ReceiptExtraction:
    return ReceiptExtraction(
        currency="VND", subtotal={"value": "667,000 đ"}, total={"value": "667,000 đ"},
        items=[{"name": n, "qty": q, "total_price": t} for n, q, t in _PIPU_ROWS],
    )


def _engine_returning(text: str) -> SimpleNamespace:
    return SimpleNamespace(backend=SimpleNamespace(generate=lambda **_: (text, {})))


def test_reread_fixes_multiplied_and_misaligned_rows_together():
    receipt = _pipu_receipt()
    assert verify_receipt(receipt).status == "MISMATCH"

    checked = review_line_amounts(_engine_returning('{"amounts":%s}' % _PIPU_COLUMN), Image.new("RGB", (20, 20)), receipt)
    assert verify_receipt(checked, abs_tolerance=0, rel_tolerance=0).status == "MATCH"
    grouped = {row.name: (row.qty, row.total_price) for row in grouped_items(checked.items)}
    assert grouped["TRÀ ĐÁ"] == (6, 18000)
    assert grouped["XÔI XOÀI"] == (2, 140000)
    assert grouped["KHĂN ƯỚT"] == (5, 10000)
    assert grouped["ĐU ĐỦ TÔM KHÔ"] == (2, 110000)
    assert checked.items[3].unit_price == 3000


def test_reread_accepts_printed_strings_and_dotted_floats():
    column = ["64,000", 250000, 55.000, 6000, 75000, 6000, 55000, "6.000", 70000, 70000, 10000]
    checked = review_line_amounts(
        _engine_returning('{"amounts":%s}' % str(column).replace("'", '"')),
        Image.new("RGB", (20, 20)), _pipu_receipt(),
    )
    assert verify_receipt(checked, abs_tolerance=0, rel_tolerance=0).status == "MATCH"


def test_reread_that_does_not_reconcile_is_rejected():
    wrong = list(_PIPU_COLUMN)
    wrong[-1] = 20000  # off by 10,000 from the printed total
    receipt = _pipu_receipt()
    assert review_line_amounts(_engine_returning('{"amounts":%s}' % wrong), Image.new("RGB", (20, 20)), receipt) is receipt


def test_reread_with_a_missing_row_is_rejected():
    receipt = _pipu_receipt()
    short = '{"amounts":%s}' % _PIPU_COLUMN[:-1]
    assert review_line_amounts(_engine_returning(short), Image.new("RGB", (20, 20)), receipt) is receipt


def _ollama_first_read() -> ReceiptExtraction:
    # What qwen2.5vl:3b (Ollama) extracted from the same bill: tea multiplied, one Xôi xoài misaligned.
    rows = list(_PIPU_ROWS)
    rows[10] = ("KHĂN ƯỚT", 5, 10000)
    return ReceiptExtraction(
        currency="VND", subtotal={"value": "667,000 đ"}, total={"value": "667,000 đ"},
        items=[{"name": n, "qty": q, "total_price": t} for n, q, t in rows],
    )


def test_reread_missing_one_repeated_amount_is_recovered():
    # The real re-read: 10 amounts for 11 rows, the second 70,000 dropped, with "$" signs.
    column = ["$64,000", "$250,000", "$55,000", "$6,000", "$75,000", "$6,000",
              "$55,000", "$6,000", "$70,000", "$10,000"]
    receipt = _ollama_first_read()
    checked = review_line_amounts(
        _engine_returning('{"amounts":%s}' % str(column).replace("'", '"')),
        Image.new("RGB", (20, 20)), receipt,
    )
    assert [row.total_price for row in checked.items] == _PIPU_COLUMN
    assert verify_receipt(checked, abs_tolerance=0, rel_tolerance=0).status == "MATCH"


def test_reread_with_one_extra_amount_is_recovered():
    column = _PIPU_COLUMN[:5] + [99000] + _PIPU_COLUMN[5:]   # a stray line in the middle
    checked = review_line_amounts(_engine_returning('{"amounts":%s}' % column), Image.new("RGB", (20, 20)), _pipu_receipt())
    assert [row.total_price for row in checked.items] == _PIPU_COLUMN


def test_ambiguous_gap_is_rejected():
    # Two rows of 10,000 and a column missing one 5,000: putting the first-read amount
    # back in either 10,000 row reconciles, so there is no single answer.
    receipt = ReceiptExtraction(
        currency="VND", total={"value": "25,000"},
        items=[
            {"name": "A", "qty": 1, "total_price": 10000},
            {"name": "B", "qty": 1, "total_price": 10000},
            {"name": "C", "qty": 1, "total_price": 10000},
        ],
    )
    out = review_line_amounts(_engine_returning('{"amounts":[5000,10000]}'), Image.new("RGB", (20, 20)), receipt)
    assert out is receipt


def test_reread_two_amounts_short_is_rejected():
    receipt = _pipu_receipt()
    short = '{"amounts":%s}' % _PIPU_COLUMN[:-2]
    assert review_line_amounts(_engine_returning(short), Image.new("RGB", (20, 20)), receipt) is receipt
