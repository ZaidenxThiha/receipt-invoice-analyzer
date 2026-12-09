"""Deterministic prompts for Qwen2.5-VL extraction, visual grounding, and Q&A."""

from __future__ import annotations

import json
from typing import Any

EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert multi-lingual document understanding and OCR system "
    "specializing in receipts and invoices (English, Vietnamese, Indonesian, and other languages). "
    "You always return strictly valid JSON matching the requested schema with no extra commentary."
)

EXTRACTION_PROMPT_TEMPLATE = """Analyze this receipt or invoice image carefully and extract all structured fields along with tight 2D bounding boxes (`bbox_2d`: `[x1, y1, x2, y2]`) locating each field on the image.

Return ONLY a single valid JSON object matching this exact schema (no markdown fences, no explanations):
{{
  "merchant": {{"value": "<store or business name, or null>", "bbox_2d": [x1, y1, x2, y2]}},
  "date": {{"value": "<date/time printed on receipt, or null>", "bbox_2d": [x1, y1, x2, y2]}},
  "currency": "<ISO currency code e.g. USD, VND, IDR, EUR, or null>",
  "items": [
    {{
      "name": "<item description>",
      "qty": <number or null>,
      "unit_price": <number or null>,
      "total_price": <number or null>
    }}
  ],
  "subtotal": {{"value": "<printed subtotal amount string, or null>", "bbox_2d": [x1, y1, x2, y2]}},
  "tax": {{"value": "<printed tax/VAT/PB1/PPN amount string, or null>", "bbox_2d": [x1, y1, x2, y2]}},
  "discount": {{"value": "<printed discount amount string, or null>", "bbox_2d": [x1, y1, x2, y2]}},
  "total": {{"value": "<printed final grand total amount string, or null>", "bbox_2d": [x1, y1, x2, y2]}},
  "payment_method": "<Cash, Card, QR, MoMo, etc., or null>",
  "language": "<ISO 639-1 language code: en, vi, id, etc.>"
}}

Strict Rules:
1. Extract every purchased line item in `items` in order from top to bottom. Use exactly one item per physically printed purchase row. Keep repeated product names on separate rows and read each row’s own amount. Place printed x2 or ×2 in qty, not in name. Exclude summary and payment rows. On narrow receipts an amount is often printed half a line below its item name: pair amounts with names strictly in order, so the Nth amount in the right column belongs to the Nth item row.
2. For numeric fields inside `items` (`qty`, `unit_price`, `total_price`), output plain JSON numbers without currency symbols or thousands separators (e.g., `45000` for `45.000đ` or `Rp 45.000`, `12.5` for `$12.50`). When a receipt shows a single rightmost amount column (`AMOUNT` / `THÀNH TIỀN`), that printed number is ALREADY `total_price` for the line — do NOT multiply it by `qty` again (set `unit_price` to `total_price / qty` or `null`).
3. For `subtotal.value`, `tax.value`, `discount.value`, and `total.value`, transcribe the exact printed amount string from the receipt. If a field is NOT explicitly printed on the receipt (or is blurred/unreadable), set BOTH `"value": null` and `"bbox_2d": null`. Do NOT copy `total` into `subtotal` if no separate subtotal line is printed, and do NOT guess blurred store names or dates.
4. MANDATORY GROUNDING: For EVERY non-null grounded field (`merchant`, `date`, `subtotal`, `tax`, `discount`, and especially `total`), you MUST include `"bbox_2d": [x1, y1, x2, y2]` tightly enclosing the printed text/number on the receipt.{coord_hint}
5. Vietnamese: the right-hand Thành tiền column contains final per-row amounts. A separate Thành tiền summary immediately above Tổng tiền is the subtotal. Tổng tiền, Tổng cộng and Tổng thanh toán are grand total labels. Treat only explicit tax lines (Thuế, VAT, GST, PB1, PPN) as tax. Never use a subtotal, grand total, or transfer amount as tax. If no tax line is visible, set tax.value and tax.bbox_2d to null. Detect the receipt language.
6. Output ONLY valid JSON."""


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
