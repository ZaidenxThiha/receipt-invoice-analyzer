"""Conservative rereading and grouping of receipt line amounts."""

import re
from math import isclose, isfinite

from PIL import Image

from src.amounts import fix_zero_decimal_number, parse_amount
from src.schema import LineItem, ReceiptExtraction
from src.verifier import verify_receipt
from src.vlm_engine import VLMEngine, extract_json_from_text


def review_line_amounts(
    engine: VLMEngine, image: Image.Image, receipt: ReceiptExtraction
) -> ReceiptExtraction:
    """Re-read the printed amount column and keep it only if it reconciles exactly."""
    if receipt.currency != "VND" or not receipt.items:
        return receipt

    # If exactly one quantity explains the entire discrepancy, use the printed
    # subtotal and total to corroborate the correction before asking Qwen again.
    original = verify_receipt(receipt, abs_tolerance=0, rel_tolerance=0)
    if (
        original.items_sum is not None
        and original.extracted_subtotal is not None
        and original.extracted_total is not None
        and all(item.total_price is not None for item in receipt.items)
    ):
        difference = original.items_sum - original.extracted_subtotal
        if difference > 0:
            matches = []
            for index, item in enumerate(receipt.items):
                if not item.qty or item.qty <= 1 or not isfinite(item.qty):
                    continue
                amount = item.total_price / item.qty
                if amount > 0 and amount.is_integer() and item.total_price - amount == difference:
                    matches.append((index, amount))
            if len(matches) == 1:
                index, amount = matches[0]
                items = receipt.items.copy()
                items[index] = items[index].model_copy(update={
                    "total_price": amount,
                    "unit_price": amount / items[index].qty,
                })
                candidate = receipt.model_copy(update={"items": items})
                if verify_receipt(candidate, abs_tolerance=0, rel_tolerance=0).status == "MATCH":
                    return candidate

    try:
        response, _ = engine.backend.generate(
            image=image,
            system_prompt="Read printed numbers literally. Return JSON only.",
            user_prompt=(
                'Transcribe the right-side item amount column from top to bottom. Return {"amounts":[...]} '
                "using one whole VND number per printed item row. Do not multiply or calculate. Ignore "
                "quantities in the left column. Stop at the first summary row. Do not include the "
                "subtotal, total, tax or payment QR."
            ),
            max_new_tokens=max(180, len(receipt.items) * 12),
        )
        amounts = extract_json_from_text(response).get("amounts")
    except Exception:
        return receipt
    if not isinstance(amounts, list) or any(item.total_price is None for item in receipt.items):
        return receipt
    column = [_whole_amount(value) for value in amounts]
    if any(amount is None for amount in column):
        return receipt

    # The column is read top to bottom with one amount per item row, so the Nth
    # amount belongs to the Nth row. That fixes both multiplied rows (x2 at 6,000
    # read as 12,000) and amounts paired with the wrong row. A correction is kept
    # only if the rows then add up exactly to the printed subtotal and total.
    #
    # Re-reads often drop one of two identical amounts in a row, or add one stray
    # line. When the column is exactly one off, every placement of the gap is tried
    # (keeping that row's first-read amount, or skipping the extra value), and the
    # result is kept only if exactly one placement reconciles.
    rows = len(receipt.items)
    if len(column) == rows:
        columns = [column]
    elif len(column) == rows - 1:
        columns = [
            column[:k] + [int(receipt.items[k].total_price)] + column[k:]
            for k in range(rows)
            if float(receipt.items[k].total_price).is_integer()
        ]
    elif len(column) == rows + 1:
        restored = _restore_skipped_copy(receipt, column)
        if restored is not None:
            return restored
        columns = [column[:k] + column[k + 1:] for k in range(len(column))]
    else:
        return receipt

    reconciled: list[ReceiptExtraction] = []
    for candidate_column in columns:
        candidate = _apply_column(receipt, candidate_column)
        if candidate is not None and all(candidate.items != c.items for c in reconciled):
            reconciled.append(candidate)
    return reconciled[0] if len(reconciled) == 1 else receipt


def read_again(engine: VLMEngine, image: Image.Image) -> ReceiptExtraction | None:
    """Read the photo once more at another size; return it only if that bill adds up exactly."""
    reader = getattr(engine, "second_reader", lambda: None)()
    if reader is None:
        return None
    receipt = reader.extract(image).extraction
    if receipt is None or not receipt.items:
        return None
    verification = verify_receipt(receipt, abs_tolerance=0, rel_tolerance=0)
    reconciled = verification.status == "MATCH" and verification.items_sum is not None
    return receipt if reconciled else None


def _restore_skipped_copy(receipt: ReceiptExtraction, column: list[int]) -> ReceiptExtraction | None:
    """Put back one of two identical neighbouring rows that the first read skipped.

    The re-read column must hold the first read's amounts plus one repeated neighbour,
    and the restored rows must add up exactly to the printed bill.
    """
    first_read = [item.total_price for item in receipt.items]
    for k in range(1, len(column)):
        if column[k] == column[k - 1] and column[:k] + column[k + 1:] == first_read:
            items = receipt.items[:k] + [receipt.items[k - 1].model_copy()] + receipt.items[k:]
            candidate = receipt.model_copy(update={"items": items})
            verification = verify_receipt(candidate, abs_tolerance=0, rel_tolerance=0)
            anchored = verification.extracted_total is not None or verification.extracted_subtotal is not None
            return candidate if verification.status == "MATCH" and anchored else None
    return None


def _apply_column(receipt: ReceiptExtraction, column: list[int]) -> ReceiptExtraction | None:
    """Give each row its column amount; return the receipt only if it reconciles exactly."""
    corrected = []
    for item, amount in zip(receipt.items, column):
        if amount == item.total_price:
            corrected.append(item)
            continue
        qty = item.qty if item.qty and item.qty > 0 and isfinite(item.qty) else None
        corrected.append(item.model_copy(update={
            "total_price": float(amount),
            "unit_price": amount / qty if qty else None,
        }))

    candidate = receipt.model_copy(update={"items": corrected})
    verification = verify_receipt(candidate, abs_tolerance=0, rel_tolerance=0)
    anchored = verification.extracted_total is not None or verification.extracted_subtotal is not None
    if verification.status == "MATCH" and anchored and candidate.items != receipt.items:
        return candidate
    return None


def _whole_amount(value: object) -> int | None:
    """A non-negative whole VND amount from a re-read value (number or printed string)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = parse_amount(value, "VND")
    if isinstance(value, float):
        value = fix_zero_decimal_number(value, "VND")
        if value is None or not value.is_integer():
            return None
        value = int(value)
    if not isinstance(value, int) or value < 0:
        return None
    if 0 < value < 1000:
        # JSON reads a printed "55.000" as 55; no VND line item costs under 1,000 đ.
        value *= 1000
    return value


def grouped_items(items: list[LineItem]) -> list[LineItem]:
    """Group fully priced copies for display, preserving original rows elsewhere."""
    displayed: list[LineItem] = []
    positions: dict[str, int] = {}
    for item in items:
        name = item.name.strip()
        suffix = re.search(r"\s+[x×]\s*(\d+(?:\.\d+)?)$", name, re.IGNORECASE)
        if suffix and item.qty == float(suffix[1]):
            name = name[:suffix.start()]
        row = item.model_copy(update={"name": name})
        if (
            not name or row.qty is None or row.total_price is None
            or not isfinite(row.qty) or not isfinite(row.total_price) or row.qty <= 0
        ):
            displayed.append(row)
            continue
        key = " ".join(name.casefold().split())
        if key not in positions:
            positions[key] = len(displayed)
            displayed.append(row)
            continue
        position = positions[key]
        previous = displayed[position]
        previous_unit = previous.total_price / previous.qty
        row_unit = row.total_price / row.qty
        displayed[position] = previous.model_copy(update={
            "qty": previous.qty + row.qty,
            "total_price": round(previous.total_price + row.total_price, 4),
            "unit_price": row_unit if isclose(previous_unit, row_unit) else None,
            "bbox_2d": None,
        })
    return displayed
