"""Evaluation metrics for receipt extraction: normalized matching, Precision/Recall/F1, and latency."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.verifier import parse_amount


def normalize_text(text: str | None) -> str:
    """Normalize text for string exact-match comparison."""
    if text is None:
        return ""
    cleaned = re.sub(r"[\s_\-]+", " ", str(text).strip().lower())
    cleaned = re.sub(r"[^\w\s.]", "", cleaned)
    return cleaned.strip()


def normalize_amount_value(
    value: Any,
    currency_hint: str | None = "IDR",
) -> float | None:
    """Parse monetary strings into canonical float values for comparison."""
    return parse_amount(value, currency_hint=currency_hint)


def amounts_match(
    pred: Any,
    gt: Any,
    currency_hint: str | None = "IDR",
    abs_tol: float = 1.0,
    rel_tol: float = 0.005,
) -> bool:
    """Return True if two monetary values match numerically (or via normalized string match)."""
    p_num = normalize_amount_value(pred, currency_hint=currency_hint)
    g_num = normalize_amount_value(gt, currency_hint=currency_hint)
    if p_num is not None and g_num is not None:
        tol = max(abs_tol, rel_tol * max(abs(p_num), abs(g_num), 1.0))
        return abs(p_num - g_num) <= tol
    p_str = normalize_text(pred)
    g_str = normalize_text(gt)
    return bool(p_str and g_str and p_str == g_str)


def _first_scalar(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, list):
        for item in reversed(val):
            s = _first_scalar(item)
            if s is not None:
                return s
        return None
    if isinstance(val, dict):
        for v in val.values():
            s = _first_scalar(v)
            if s is not None:
                return s
        return None
    text = str(val).strip()
    return text if text else None


def parse_cord_ground_truth(ground_truth_raw: str | dict[str, Any]) -> dict[str, Any]:
    """Extract canonical fields from a CORD-v2 ``ground_truth`` JSON payload.

    Handles CORD-v2 schema variations where ``menu``, ``sub_total``, or ``total``
    may be either a single dict or a list of dicts.
    """
    gt_obj = (
        json.loads(ground_truth_raw)
        if isinstance(ground_truth_raw, str)
        else ground_truth_raw
    )
    gt_parse = gt_obj.get("gt_parse", gt_obj) or {}

    # Menu items
    menu = gt_parse.get("menu")
    if isinstance(menu, dict):
        menu_items = [menu]
    elif isinstance(menu, list):
        menu_items = [m for m in menu if isinstance(m, dict)]
    else:
        menu_items = []

    # Subtotal & Tax
    sub_total_raw = gt_parse.get("sub_total")
    subtotal_price = None
    tax_price = None
    if isinstance(sub_total_raw, dict):
        subtotal_price = _first_scalar(sub_total_raw.get("subtotal_price"))
        tax_price = _first_scalar(sub_total_raw.get("tax_price"))
    elif isinstance(sub_total_raw, list):
        for entry in sub_total_raw:
            if isinstance(entry, dict):
                if entry.get("subtotal_price") and subtotal_price is None:
                    subtotal_price = _first_scalar(entry.get("subtotal_price"))
                if entry.get("tax_price") and tax_price is None:
                    tax_price = _first_scalar(entry.get("tax_price"))

    # Total
    total_raw = gt_parse.get("total")
    total_price = None
    if isinstance(total_raw, dict):
        total_price = _first_scalar(total_raw.get("total_price"))
    elif isinstance(total_raw, list):
        for entry in total_raw:
            if isinstance(entry, dict) and entry.get("total_price"):
                total_price = _first_scalar(entry.get("total_price"))

    return {
        "total": total_price,
        "subtotal": subtotal_price,
        "tax": tax_price,
        "item_count": len(menu_items),
        "menu_names": [_first_scalar(m.get("nm")) for m in menu_items if _first_scalar(m.get("nm"))],
    }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def compute_field_prf(
    records: list[dict[str, Any]],
    field_name: str,
    currency_hint: str = "IDR",
) -> dict[str, Any]:
    """Compute TP/FP/FN/TN, Exact Match, Precision, Recall, and F1 for a monetary field."""
    tp = fp = fn = tn = 0
    present_gt = 0

    for rec in records:
        gt_val = rec.get("ground_truth", {}).get(field_name)
        pred_ext = rec.get("prediction") or {}
        pred_field = pred_ext.get(field_name)
        pred_val = (
            pred_field.get("value")
            if isinstance(pred_field, dict)
            else pred_field
        )

        gt_num = normalize_amount_value(gt_val, currency_hint=currency_hint)
        pred_num = normalize_amount_value(pred_val, currency_hint=currency_hint)

        gt_present = gt_num is not None
        pred_present = pred_num is not None

        if gt_present:
            present_gt += 1

        if gt_present and pred_present:
            if amounts_match(pred_val, gt_val, currency_hint=currency_hint):
                tp += 1
            else:
                fp += 1
                fn += 1
        elif gt_present and not pred_present:
            fn += 1
        elif not gt_present and pred_present:
            fp += 1
        else:
            tn += 1

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    exact_match_on_gt = _safe_div(tp, present_gt)
    exact_match_overall = _safe_div(tp + tn, len(records))

    return {
        "field": field_name,
        "gt_support": present_gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "exact_match_pct": round(exact_match_on_gt * 100.0, 2),
        "overall_accuracy_pct": round(exact_match_overall * 100.0, 2),
        "precision_pct": round(precision * 100.0, 2),
        "recall_pct": round(recall * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
    }


def evaluate_predictions(
    records: list[dict[str, Any]],
    currency_hint: str = "IDR",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute aggregate metrics, summary DataFrame, and per-sample breakdown DataFrame."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot evaluate an empty list of prediction records.")

    field_names = ["total", "subtotal", "tax"]
    field_stats = {f: compute_field_prf(records, f, currency_hint=currency_hint) for f in field_names}

    # Micro-averaged P/R/F1 across all 3 monetary fields
    total_tp = sum(s["tp"] for s in field_stats.values())
    total_fp = sum(s["fp"] for s in field_stats.values())
    total_fn = sum(s["fn"] for s in field_stats.values())
    micro_p = _safe_div(total_tp, total_tp + total_fp)
    micro_r = _safe_div(total_tp, total_tp + total_fn)
    micro_f1 = _safe_div(2 * micro_p * micro_r, micro_p + micro_r)

    macro_f1 = sum(s["f1_pct"] for s in field_stats.values()) / len(field_names)

    # Item count accuracy, JSON validity, arithmetic check, and latency
    item_exact = 0
    item_abs_errors: list[int] = []
    json_valid_count = 0
    arith_match_count = 0
    arith_verifiable_count = 0
    latencies: list[float] = []
    per_sample_rows: list[dict[str, Any]] = []

    for rec in records:
        gt = rec.get("ground_truth", {})
        pred = rec.get("prediction")
        is_valid = bool(rec.get("json_valid", pred is not None))
        if is_valid:
            json_valid_count += 1

        latency = float(rec.get("elapsed_sec", 0.0))
        latencies.append(latency)

        pred_items = (pred or {}).get("items", []) if isinstance(pred, dict) else []
        gt_count = int(gt.get("item_count", 0))
        pred_count = len(pred_items)
        item_err = abs(pred_count - gt_count)
        item_abs_errors.append(item_err)
        if pred_count == gt_count:
            item_exact += 1

        verif_status = (rec.get("verification") or {}).get("status", "INSUFFICIENT_DATA")
        if verif_status in ("MATCH", "MISMATCH"):
            arith_verifiable_count += 1
            if verif_status == "MATCH":
                arith_match_count += 1

        pred_total = ((pred or {}).get("total") or {}).get("value") if isinstance(pred, dict) else None
        pred_sub = ((pred or {}).get("subtotal") or {}).get("value") if isinstance(pred, dict) else None
        pred_tax = ((pred or {}).get("tax") or {}).get("value") if isinstance(pred, dict) else None

        per_sample_rows.append(
            {
                "sample_id": rec.get("sample_id"),
                "json_valid": is_valid,
                "gt_total": gt.get("total"),
                "pred_total": pred_total,
                "total_match": amounts_match(pred_total, gt.get("total"), currency_hint=currency_hint)
                if gt.get("total") is not None
                else (pred_total is None),
                "gt_subtotal": gt.get("subtotal"),
                "pred_subtotal": pred_sub,
                "subtotal_match": amounts_match(pred_sub, gt.get("subtotal"), currency_hint=currency_hint)
                if gt.get("subtotal") is not None
                else (pred_sub is None),
                "gt_tax": gt.get("tax"),
                "pred_tax": pred_tax,
                "tax_match": amounts_match(pred_tax, gt.get("tax"), currency_hint=currency_hint)
                if gt.get("tax") is not None
                else (pred_tax is None),
                "gt_item_count": gt_count,
                "pred_item_count": pred_count,
                "item_count_match": pred_count == gt_count,
                "arithmetic_status": verif_status,
                "elapsed_sec": round(latency, 3),
            }
        )

    lat_series = pd.Series(latencies, dtype=float)
    summary_dict = {
        "num_samples": n,
        "json_validity_pct": round(_safe_div(json_valid_count, n) * 100.0, 2),
        "item_count_exact_match_pct": round(_safe_div(item_exact, n) * 100.0, 2),
        "item_count_mae": round(sum(item_abs_errors) / n, 3),
        "micro_precision_pct": round(micro_p * 100.0, 2),
        "micro_recall_pct": round(micro_r * 100.0, 2),
        "micro_f1_pct": round(micro_f1 * 100.0, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "arithmetic_match_rate_pct": round(_safe_div(arith_match_count, arith_verifiable_count) * 100.0, 2),
        "avg_latency_sec": round(float(lat_series.mean()), 3),
        "median_latency_sec": round(float(lat_series.median()), 3),
        "p95_latency_sec": round(float(lat_series.quantile(0.95)), 3),
        "min_latency_sec": round(float(lat_series.min()), 3),
        "max_latency_sec": round(float(lat_series.max()), 3),
        "fields": field_stats,
    }

    # Build clean flat summary table for metrics_summary.csv
    summary_rows = [
        {
            "metric": "Total Price",
            "category": "Field",
            "exact_match_pct": field_stats["total"]["exact_match_pct"],
            "precision_pct": field_stats["total"]["precision_pct"],
            "recall_pct": field_stats["total"]["recall_pct"],
            "f1_pct": field_stats["total"]["f1_pct"],
            "support": field_stats["total"]["gt_support"],
        },
        {
            "metric": "Subtotal",
            "category": "Field",
            "exact_match_pct": field_stats["subtotal"]["exact_match_pct"],
            "precision_pct": field_stats["subtotal"]["precision_pct"],
            "recall_pct": field_stats["subtotal"]["recall_pct"],
            "f1_pct": field_stats["subtotal"]["f1_pct"],
            "support": field_stats["subtotal"]["gt_support"],
        },
        {
            "metric": "Tax",
            "category": "Field",
            "exact_match_pct": field_stats["tax"]["exact_match_pct"],
            "precision_pct": field_stats["tax"]["precision_pct"],
            "recall_pct": field_stats["tax"]["recall_pct"],
            "f1_pct": field_stats["tax"]["f1_pct"],
            "support": field_stats["tax"]["gt_support"],
        },
        {
            "metric": "Item Count",
            "category": "Structure",
            "exact_match_pct": summary_dict["item_count_exact_match_pct"],
            "precision_pct": math.nan,
            "recall_pct": math.nan,
            "f1_pct": summary_dict["item_count_exact_match_pct"],
            "support": n,
        },
        {
            "metric": "JSON Validity",
            "category": "Reliability",
            "exact_match_pct": summary_dict["json_validity_pct"],
            "precision_pct": math.nan,
            "recall_pct": math.nan,
            "f1_pct": summary_dict["json_validity_pct"],
            "support": n,
        },
        {
            "metric": "Overall Micro-F1 (Monetary)",
            "category": "Aggregate",
            "exact_match_pct": summary_dict["micro_recall_pct"],
            "precision_pct": summary_dict["micro_precision_pct"],
            "recall_pct": summary_dict["micro_recall_pct"],
            "f1_pct": summary_dict["micro_f1_pct"],
            "support": total_tp + total_fn,
        },
        {
            "metric": "Arithmetic Verification Rate",
            "category": "Verification",
            "exact_match_pct": summary_dict["arithmetic_match_rate_pct"],
            "precision_pct": math.nan,
            "recall_pct": math.nan,
            "f1_pct": summary_dict["arithmetic_match_rate_pct"],
            "support": arith_verifiable_count,
        },
        {
            "metric": "Avg Latency (sec)",
            "category": "Performance",
            "exact_match_pct": summary_dict["avg_latency_sec"],
            "precision_pct": summary_dict["median_latency_sec"],
            "recall_pct": summary_dict["p95_latency_sec"],
            "f1_pct": summary_dict["max_latency_sec"],
            "support": n,
        },
    ]

    summary_df = pd.DataFrame(summary_rows)
    per_sample_df = pd.DataFrame(per_sample_rows)
    return summary_dict, summary_df, per_sample_df


def save_evaluation_reports(
    records: list[dict[str, Any]],
    output_dir: Path,
    currency_hint: str = "IDR",
) -> dict[str, Any]:
    """Compute metrics from ``records`` and write CSV + JSON summaries to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_dict, summary_df, per_sample_df = evaluate_predictions(
        records,
        currency_hint=currency_hint,
    )
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    per_sample_df.to_csv(output_dir / "per_sample_metrics.csv", index=False)
    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_dict, fh, indent=2, ensure_ascii=False)
    return summary_dict
