"""Benchmark Qwen2.5-VL on the naver-clova-ix/cord-v2 test split."""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running as `python eval/run_cord_eval.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset
from PIL import Image

from eval.generate_charts import generate_all_charts
from eval.metrics import parse_cord_ground_truth, save_evaluation_reports
from src.config import get_default_config
from src.verifier import verify_receipt
from src.visualizer import draw_grounded_boxes
from src.vlm_engine import VLMEngine


def _to_pil_image(raw_img: Any) -> Image.Image:
    """Convert Hugging Face dataset image field (PIL.Image or parquet dict) into RGB PIL.Image."""
    if isinstance(raw_img, Image.Image):
        return raw_img.convert("RGB")
    if isinstance(raw_img, dict):
        if raw_img.get("bytes"):
            return Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
        if raw_img.get("path"):
            return Image.open(raw_img["path"]).convert("RGB")
    raise TypeError(f"Unsupported image format from dataset: {type(raw_img)!r}")


def run_evaluation(
    num_samples: int = 30,
    backend: str = "local",
    output_dir: Path | None = None,
    model_id: str | None = None,
    max_pixels: int | None = None,
    save_visuals: int = 8,
    split: str = "test",
) -> dict[str, Any]:
    """Run end-to-end CORD-v2 evaluation, save JSON/CSV summaries, and export PNG charts."""
    out_dir = output_dir or (PROJECT_ROOT / "data" / "eval_results")
    vis_dir = out_dir / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_default_config()
    if model_id:
        if backend == "local":
            cfg.local_model_id = model_id
        else:
            cfg.api_model_name = model_id
    if max_pixels:
        cfg.max_pixels = max_pixels

    print(f"[CORD-v2 Eval] Loading dataset 'naver-clova-ix/cord-v2' (split={split})...", flush=True)
    if split == "test":
        dataset = load_dataset(
            "naver-clova-ix/cord-v2",
            data_files={"test": "data/test-*.parquet"},
            split="test",
        )
    else:
        dataset = load_dataset("naver-clova-ix/cord-v2", split=split)

    total_available = len(dataset)
    n = min(num_samples, total_available)
    print(
        f"[CORD-v2 Eval] Loaded {total_available} test receipts. Evaluating {n} samples "
        f"with backend='{backend}' (device={cfg.device})...",
        flush=True,
    )

    engine = VLMEngine(backend=backend, config=cfg)  # type: ignore[arg-type]
    if backend == "local":
        load_sec = engine.warmup()
        print(f"[CORD-v2 Eval] Model loaded onto {cfg.device} in {load_sec:.2f}s.", flush=True)

    records: list[dict[str, Any]] = []
    for idx in range(n):
        sample = dataset[idx]
        image: Image.Image = _to_pil_image(sample["image"])
        gt = parse_cord_ground_truth(sample["ground_truth"])

        result = engine.extract(image)
        verification = verify_receipt(result.extraction) if result.extraction else None

        grounded_rel: str | None = None
        raw_rel: str | None = None
        if idx < save_visuals:
            raw_path = vis_dir / f"sample_{idx:03d}_raw.jpg"
            image.save(raw_path, format="JPEG", quality=90)
            raw_rel = str(raw_path.relative_to(out_dir))

            if result.extraction is not None:
                grounded_img = draw_grounded_boxes(
                    image,
                    result.extraction,
                    coord_space="pixel",
                    show_values=True,
                )
                grounded_path = vis_dir / f"sample_{idx:03d}_grounded.jpg"
                grounded_img.save(grounded_path, format="JPEG", quality=92)
                grounded_rel = str(grounded_path.relative_to(out_dir))

        pred_total = result.extraction.total.value if result.extraction else None
        verif_status = verification.status if verification else "INSUFFICIENT_DATA"

        print(
            f"  [{idx + 1:>3}/{n}] valid={result.json_valid} | "
            f"pred_total={pred_total!r} vs gt_total={gt['total']!r} | "
            f"items={len(result.extraction.items) if result.extraction else 0}/{gt['item_count']} | "
            f"arith={verif_status} | {result.elapsed_sec:.2f}s",
            flush=True,
        )

        records.append(
            {
                "sample_id": idx,
                "ground_truth": gt,
                "prediction": result.extraction.model_dump() if result.extraction else None,
                "verification": verification.model_dump() if verification else None,
                "raw_text": result.raw_text,
                "json_valid": result.json_valid,
                "error": result.error,
                "elapsed_sec": result.elapsed_sec,
                "backend": result.backend,
                "model_name": result.model_name,
                "image_path": raw_rel,
                "grounded_image_path": grounded_rel,
            }
        )

    predictions_payload = {
        "dataset": "naver-clova-ix/cord-v2",
        "split": split,
        "num_samples": n,
        "backend": backend,
        "model_name": engine.model_name,
        "device": cfg.device if backend == "local" else "api",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "samples": records,
    }

    predictions_path = out_dir / "predictions.json"
    with open(predictions_path, "w", encoding="utf-8") as fh:
        json.dump(predictions_payload, fh, indent=2, ensure_ascii=False)

    summary = save_evaluation_reports(records, out_dir, currency_hint="IDR")
    charts = generate_all_charts(predictions_path, out_dir)

    print("\n" + "=" * 64)
    print(f"CORD-v2 Evaluation Complete ({n} samples | {engine.model_name})")
    print("=" * 64)
    print(f"  JSON Validity Rate : {summary['json_validity_pct']:.2f}%")
    print(f"  Total Exact Match  : {summary['fields']['total']['exact_match_pct']:.2f}% (F1: {summary['fields']['total']['f1_pct']:.2f}%)")
    print(f"  Subtotal Exact     : {summary['fields']['subtotal']['exact_match_pct']:.2f}% (F1: {summary['fields']['subtotal']['f1_pct']:.2f}%)")
    print(f"  Tax Exact Match    : {summary['fields']['tax']['exact_match_pct']:.2f}% (F1: {summary['fields']['tax']['f1_pct']:.2f}%)")
    print(f"  Item Count Exact   : {summary['item_count_exact_match_pct']:.2f}% (MAE: {summary['item_count_mae']:.2f})")
    print(f"  Overall Micro-F1   : {summary['micro_f1_pct']:.2f}%")
    print(f"  Arithmetic Match   : {summary['arithmetic_match_rate_pct']:.2f}%")
    print(f"  Avg / Med Latency  : {summary['avg_latency_sec']:.2f}s / {summary['median_latency_sec']:.2f}s")
    print("-" * 64)
    print(f"  Predictions saved  : {predictions_path}")
    print(f"  Metrics CSV saved  : {out_dir / 'metrics_summary.csv'}")
    for cname, cpath in charts.items():
        print(f"  Chart ({cname}): {cpath}")
    print("=" * 64)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-VL on naver-clova-ix/cord-v2.")
    parser.add_argument("--num_samples", type=int, default=30, help="Number of test receipts to evaluate (default: 30, max: 100)")
    parser.add_argument("--backend", choices=["local", "api"], default="local", help="Inference backend (local or api)")
    parser.add_argument("--model_id", type=str, default=None, help="Override local HF model ID or API model name")
    parser.add_argument("--max_pixels", type=int, default=None, help="Override Qwen2.5-VL max_pixels limit")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "eval_results", help="Output directory")
    parser.add_argument("--save_visuals", type=int, default=8, help="Number of grounded receipt images to save for sample_grid.png")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (default: test)")
    args = parser.parse_args()

    run_evaluation(
        num_samples=args.num_samples,
        backend=args.backend,
        output_dir=args.output_dir,
        model_id=args.model_id,
        max_pixels=args.max_pixels,
        save_visuals=args.save_visuals,
        split=args.split,
    )


if __name__ == "__main__":
    main()
