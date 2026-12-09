"""Scoring for the Vietnamese receipt test set (labels in data/vn_testset/labels)."""

from __future__ import annotations

import re
import statistics
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from src.amounts import parse_amount

SCALAR_FIELDS = ("merchant", "date", "subtotal", "tax", "discount", "total")
AMOUNT_FIELDS = ("subtotal", "tax", "discount", "total")
NAME_MATCH = 0.6       # name similarity needed to pair a predicted item with a labelled one
MERCHANT_MATCH = 0.8


def fold(text: str | None, keep_accents: bool = False) -> str:
    """Lowercase, collapse spaces, drop punctuation; optionally strip Vietnamese accents."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text)).casefold()
    if not keep_accents:
        text = unicodedata.normalize("NFD", text.replace("đ", "d"))
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def similarity(a: str | None, b: str | None) -> float:
    fa, fb = fold(a), fold(b)
    if not fa or not fb:
        return 0.0
    return SequenceMatcher(None, fa, fb).ratio()


def normalize_date(text: str | None) -> str | None:
    """First d/m/y date in the text as 'dd/mm/yyyy' (a time after it is ignored)."""
    if not text:
        return None
    m = re.search(r"(\d{1,4})[/.\-](\d{1,2})[/.\-](\d{1,4})", str(text))
    if not m:
        return None
    a, b, c = m.groups()
    if len(a) == 4:  # yyyy-mm-dd
        a, c = c, a
    if len(c) == 2:
        c = "20" + c
    return f"{int(a):02d}/{int(b):02d}/{c}"


def _amount(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("value")
    return parse_amount(value, "VND", strict=True)


def _text(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("value")
    return str(value) if value not in (None, "") else None


def field_correct(field: str, label: Any, pred: Any) -> bool:
    """Absent in both counts as correct: a field the receipt does not print must stay null."""
    if field in AMOUNT_FIELDS:
        gt, got = _amount(label), _amount(pred)
        if gt is None or gt == 0 and field in ("tax", "discount"):
            return got is None or got == 0
        return got is not None and abs(abs(got) - abs(gt)) < 1
    if field == "date":
        return normalize_date(_text(label)) == normalize_date(_text(pred))
    gt_text, got_text = _text(label), _text(pred)
    if not gt_text:
        return not got_text
    return similarity(gt_text, got_text) >= MERCHANT_MATCH


def match_items(label_items: list[dict], pred_items: list[dict]) -> list[tuple[int, int]]:
    """Pair predicted rows with labelled rows: same amount and a similar name, in reading order.

    Order-preserving greedy matching, so two identical "TRÀ ĐÁ x2 6,000" rows each
    need their own predicted row.
    """
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for gi, gt in enumerate(label_items):
        gt_amount = _amount(gt.get("total_price"))
        best, best_score = None, NAME_MATCH
        for pi, pred in enumerate(pred_items):
            if pi in used or _amount(pred.get("total_price")) != gt_amount:
                continue
            score = similarity(gt.get("name"), pred.get("name"))
            if score >= best_score:
                best, best_score = pi, score
                if score == 1.0:
                    break
        if best is not None:
            used.add(best)
            pairs.append((gi, best))
    return pairs


def _prf(tp: int, n_pred: int, n_gt: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else (1.0 if not n_gt else 0.0)
    r = tp / n_gt if n_gt else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score_sample(label: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    """Score one receipt. ``pred`` is a ReceiptExtraction dump, or None if extraction failed."""
    pred = pred or {}
    gt_items = label.get("items") or []
    pred_items = pred.get("items") or []
    row: dict[str, Any] = {"id": label["id"], "readable": bool(pred)}

    for field in SCALAR_FIELDS:
        row[f"{field}_ok"] = field_correct(field, label.get(field), pred.get(field))

    pairs = match_items(gt_items, pred_items)
    gt_amounts = sorted(a for a in (_amount(i.get("total_price")) for i in gt_items) if a is not None)
    pred_amounts = [a for a in (_amount(i.get("total_price")) for i in pred_items) if a is not None]
    amount_tp = 0
    pool = list(gt_amounts)
    for a in pred_amounts:
        if a in pool:
            pool.remove(a)
            amount_tp += 1

    row.update(
        gt_items=len(gt_items),
        pred_items=len(pred_items),
        item_tp=len(pairs),
        item_count_ok=len(gt_items) == len(pred_items),
        # Amounts read correctly, ignoring which row they were given to.
        amount_tp=amount_tp,
        # Of paired rows, names that are exact including Vietnamese accents.
        exact_names=sum(
            fold(gt_items[g].get("name"), keep_accents=True) == fold(pred_items[p].get("name"), keep_accents=True)
            for g, p in pairs
        ),
    )
    row["items_ok"] = row["item_tp"] == len(gt_items) == len(pred_items)
    row["receipt_ok"] = row["items_ok"] and all(row[f"{f}_ok"] for f in SCALAR_FIELDS)
    return row


def summarize(rows: list[dict[str, Any]], latencies: list[float]) -> dict[str, Any]:
    """Aggregate per-receipt scores into the headline metrics (percentages)."""
    n = len(rows)
    if not n:
        raise ValueError("No verified receipts to score.")

    def pct(k: int, d: int) -> float:
        return round(100.0 * k / d, 2) if d else 0.0

    tp = sum(r["item_tp"] for r in rows)
    n_pred = sum(r["pred_items"] for r in rows)
    n_gt = sum(r["gt_items"] for r in rows)
    p, r_, f = _prf(tp, n_pred, n_gt)
    _, _, amount_f = _prf(sum(r["amount_tp"] for r in rows), n_pred, n_gt)
    lat = sorted(latencies) or [0.0]

    return {
        "receipts": n,
        "readable_pct": pct(sum(r["readable"] for r in rows), n),
        "receipt_fully_correct_pct": pct(sum(r["receipt_ok"] for r in rows), n),
        "items_all_correct_pct": pct(sum(r["items_ok"] for r in rows), n),
        "fields_pct": {f_: pct(sum(r[f"{f_}_ok"] for r in rows), n) for f_ in SCALAR_FIELDS},
        "item_precision_pct": round(100 * p, 2),
        "item_recall_pct": round(100 * r_, 2),
        "item_f1_pct": round(100 * f, 2),
        "item_amount_f1_pct": round(100 * amount_f, 2),
        "item_count_exact_pct": pct(sum(r["item_count_ok"] for r in rows), n),
        "item_name_exact_pct": pct(sum(r["exact_names"] for r in rows), tp),
        "latency_mean_sec": round(statistics.fmean(lat), 2),
        "latency_median_sec": round(statistics.median(lat), 2),
        "latency_p95_sec": round(lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))], 2),
    }
