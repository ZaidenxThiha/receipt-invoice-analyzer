"""Deterministic prompts for Qwen2.5-VL extraction, visual grounding, and Q&A."""

from __future__ import annotations

import json
from typing import Any

EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert multi-lingual document understanding and OCR system "
    "specializing in receipts and invoices (English, Vietnamese, Indonesian, and other languages). "
    "You always return strictly valid JSON matching the requested schema with no extra commentary."
)

# Compact answer format: one minified JSON line, items as [name, qty, printed amount],
# fields as [printed text, bbox]. About a third of the tokens of the earlier
# pretty-printed object, so generation is roughly 2-3x faster on any hardware.
# Asking for the printed amount (no unit price) also stops the model from
# multiplying "x2 6,000" into 12,000.
EXTRACTION_PROMPT_TEMPLATE = """Read this receipt or invoice image. Reply with ONE line of minified JSON (no line breaks, no markdown) with the keys merchant, date, currency, language, items, subtotal, tax, discount, total, payment_method. Leave out keys the receipt does not print.

Example answer for a DIFFERENT receipt. Copy its format only, never its values: every value must come from this image.
{{"merchant":["PHỞ HÀ NỘI",[120,40,480,82]],"date":["12/05/2026 19:20",[60,130,330,158]],"currency":"VND","language":"vi","items":[["PHỞ BÒ TÁI",2,"90,000"],["TRÀ ĐÁ",2,"6,000"],["QUẨY",1,"5,000"]],"subtotal":["101,000",[400,610,560,640]],"total":["101,000 đ",[380,660,560,694]],"payment_method":"Cash"}}

Rules:
1. items: one ["name", qty, "amount"] per printed purchase row, top to bottom. qty is a plain number: the printed quantity (x2 or ×2 gives 2, otherwise 1); write the name without the x2. amount is copied exactly as printed in the right-hand amount column. It is already the row total: never multiply it by qty. Keep repeated rows separate, but list each printed row once. On narrow receipts an amount is often printed half a line below its name: the Nth amount belongs to the Nth item row. Never put summary, tax or payment lines (Tổng tiền, Thành tiền:, Subtotal, Total, Total items, Tax, PB1, PPN, Service, Cash, Change, Tunai, Kembali) in items.
2. merchant, date, subtotal, tax, discount, total: ["text exactly as printed", [x1,y1,x2,y2]] with a tight box around that text.{coord_hint} merchant is the store or brand name only, never a document title such as PHIẾU TẠM TÍNH, HÓA ĐƠN, HÓA ĐƠN BÁN HÀNG, PHIẾU THANH TOÁN, RECEIPT, INVOICE or STRUK. Box the amount itself for subtotal, tax, discount and total, not its label. Leave out any of these keys that the receipt does not print or that is unreadable. Never copy total into subtotal and never guess.
3. Vietnamese: the Thành tiền column holds per-row amounts. A Thành tiền summary just above Tổng tiền is the subtotal. Tổng tiền, Tổng cộng and Tổng thanh toán are the total. Only Thuế, VAT, GST, PB1 or PPN lines are tax.
4. Output only the JSON line."""


# Values that appear only in the prompt's example. A small model sometimes copies
# them; a field whose whole value equals one of these is discarded after parsing.
EXAMPLE_ONLY_VALUES = {
    "merchant": {"PHỞ HÀ NỘI"},
    "date": {"12/05/2026 19:20"},
    "subtotal": {"101,000"},
    "total": {"101,000 đ"},
}


def build_extraction_prompt(
    coord_hint: str = "",
) -> str:
    """Build the deterministic extraction + visual grounding prompt."""
    formatted_hint = f" {coord_hint.strip()}" if coord_hint else ""
    return EXTRACTION_PROMPT_TEMPLATE.format(coord_hint=formatted_hint)


QA_SYSTEM_PROMPT = (
    "You are a helpful, precise multi-lingual receipt & invoice assistant. "
    "Answer the user's question accurately using BOTH the receipt image and the extracted JSON data. "
    "Show brief calculations when answering math, tax rate, or price comparison questions. "
    "If information is not visible in the receipt, state that clearly instead of guessing."
)


def build_qa_prompt(extraction_data: dict[str, Any] | str | None, question: str) -> str:
    """Build a grounded Document Q&A prompt combining extracted JSON and the user's question."""
    if isinstance(extraction_data, dict):
        context_str = json.dumps(extraction_data, indent=2, ensure_ascii=False)
    elif isinstance(extraction_data, str) and extraction_data.strip():
        context_str = extraction_data.strip()
    else:
        context_str = "{}"

    return (
        "Here is the structured JSON previously extracted from this receipt:\n"
        f"```json\n{context_str}\n```\n\n"
        f"User question: {question.strip()}\n\n"
        "Verify directly against the receipt image and give a concise, accurate answer."
    )


STARTER_QA_QUESTIONS: list[str] = [
    "Which item is the most expensive on this receipt?",
    "What is the effective tax / VAT percentage?",
    "Do the line item prices add up to the printed total?",
]
