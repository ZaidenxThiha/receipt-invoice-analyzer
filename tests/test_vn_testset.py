"""Tests for the Vietnamese test set scoring and the run command."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest
from PIL import Image

import eval.vn_testset as vn
from eval.vn_metrics import fold, match_items, normalize_date, score_sample, summarize
from src.schema import InferenceResult, ReceiptExtraction

ROWS = [
    ("XIÊN HEO NƯỚNG", 1, 64000), ("THÁP SƯỜN CAY (LỚN)", 1, 250000), ("ĐU ĐỦ TÔM KHÔ", 1, 55000),
    ("TRÀ ĐÁ", 2, 6000), ("TOMYUM TÔM", 1, 75000), ("TRÀ ĐÁ", 2, 6000), ("ĐU ĐỦ TÔM KHÔ", 1, 55000),
    ("TRÀ ĐÁ", 2, 6000), ("XÔI XOÀI", 1, 70000), ("XÔI XOÀI", 1, 70000), ("KHĂN ƯỚT", 5, 10000),
]
LABEL = {
    "id": "vn_001", "image": "vn_001.jpg", "verified": True, "tags": ["thermal"],
    "currency": "VND", "merchant": "BẾP THÁI NHÀ PIPU", "date": "06/08/2026",
    "items": [{"name": n, "qty": q, "total_price": t} for n, q, t in ROWS],
    "subtotal": 667000, "tax": None, "discount": None, "total": 667000,
}


def _prediction(rows, **overrides) -> dict:
    data = {
        "currency": "VND", "merchant": {"value": "BẾP THÁI NHÀ PIPU"}, "date": {"value": "06/08/2026 17:08"},
        "items": [{"name": n, "qty": q, "total_price": t} for n, q, t in rows],
        "subtotal": {"value": "667,000 đ"}, "total": {"value": "667,000 đ"},
    }
    data.update(overrides)
    return ReceiptExtraction.model_validate(data).model_dump()


def test_correct_prediction_scores_fully_correct() -> None:
    row = score_sample(LABEL, _prediction(ROWS))
    assert row["receipt_ok"] and row["items_ok"]
    assert row["item_tp"] == 11 and row["exact_names"] == 11


def test_app_scan_errors_are_counted() -> None:
    # The first read in the app: multiplied tea and towels, one Xôi xoài given 6,000.
    bad = [(n, q, t) for n, q, t in ROWS]
    bad[3] = bad[5] = bad[7] = ("TRÀ ĐÁ", 2, 12000)
    bad[8] = ("XÔI XOÀI", 1, 6000)
    bad[10] = ("KHĂN ƯỚT", 5, 50000)
    row = score_sample(LABEL, _prediction(bad))
    assert not row["items_ok"] and not row["receipt_ok"]
    assert row["item_tp"] == 6           # 11 rows, 5 wrong
    assert row["total_ok"] and row["merchant_ok"]
    # 6,000 was read correctly but given to the wrong row: amount-only scoring counts it.
    assert row["amount_tp"] == 7


def test_identical_rows_each_need_their_own_prediction() -> None:
    label_items = [{"name": "TRÀ ĐÁ", "total_price": 6000}] * 3
    assert len(match_items(label_items, [{"name": "Tra da", "total_price": 6000}])) == 1


def test_accent_misreads_still_pair_but_are_not_exact() -> None:
    rows = list(ROWS)
    rows[1] = ("THÁP SƯỜN CAY (LỌN)", 1, 250000)
    row = score_sample(LABEL, _prediction(rows))
    assert row["item_tp"] == 11 and row["exact_names"] == 10


def test_invented_tax_is_wrong_and_missing_total_is_wrong() -> None:
    row = score_sample(LABEL, _prediction(ROWS, tax={"value": "10%"}, total=None))
    assert row["tax_ok"] is True       # "10%" is a rate, not a printed tax amount
    row = score_sample(LABEL, _prediction(ROWS, tax={"value": "60.000"}, total=None))
    assert row["tax_ok"] is False and row["total_ok"] is False


def test_unreadable_output_scores_zero() -> None:
    row = score_sample(LABEL, None)
    assert not row["readable"] and row["item_tp"] == 0 and not row["receipt_ok"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("06/08/2026", "06/08/2026"), ("Ngày: 6-8-26 17:08", "06/08/2026"), ("2026-08-06", "06/08/2026"), (None, None)],
)
def test_normalize_date(text, expected) -> None:
    assert normalize_date(text) == expected


def test_fold_strips_accents_and_d() -> None:
    assert fold("ĐU ĐỦ TÔM KHÔ") == "du du tom kho"
    assert fold("Trà đá", keep_accents=True) == "trà đá"


def test_summarize_reports_pairing_gap() -> None:
    rows = [score_sample(LABEL, _prediction(ROWS)), score_sample(LABEL, None)]
    s = summarize(rows, [2.0, 4.0])
    assert s["receipts"] == 2 and s["receipt_fully_correct_pct"] == 50.0
    assert s["item_recall_pct"] == 50.0 and s["item_precision_pct"] == 100.0
    assert s["latency_mean_sec"] == 3.0


def test_run_command_end_to_end(tmp_path, monkeypatch) -> None:
    images, labels, results = tmp_path / "images", tmp_path / "labels", tmp_path / "results"
    images.mkdir()
    labels.mkdir()
    Image.new("RGB", (40, 80), "white").save(images / "vn_001.jpg")
    (labels / "vn_001.json").write_text(json.dumps(LABEL, ensure_ascii=False), encoding="utf-8")
    (labels / "vn_002.json").write_text(json.dumps({**LABEL, "id": "vn_002", "verified": False}), encoding="utf-8")
    monkeypatch.setattr(vn, "IMAGES_DIR", images)
    monkeypatch.setattr(vn, "LABELS_DIR", labels)
    monkeypatch.setattr(vn, "RESULTS_DIR", results)

    extraction = ReceiptExtraction.model_validate(_prediction(ROWS))
    engine = SimpleNamespace(
        model_name="fake/model",
        extract=lambda _img: InferenceResult(extraction=extraction, json_valid=True),
    )
    monkeypatch.setattr(vn, "_make_engine", lambda _args: engine)

    vn.cmd_run(argparse.Namespace(backend="api", model=None, max_pixels=None, name="t", no_review=False))
    summary = json.loads((results / "t" / "summary.json").read_text(encoding="utf-8"))
    assert summary["receipts"] == 1                     # unverified vn_002 is skipped
    assert summary["receipt_fully_correct_pct"] == 100.0
    assert summary["by_tag"]["thermal"]["receipts"] == 1
    assert (results / "t" / "per_receipt.csv").exists()
