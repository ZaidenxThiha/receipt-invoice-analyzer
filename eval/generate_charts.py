"""Export clean, minimalist, white-background 300 DPI report charts from CORD-v2 results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running as `python eval/generate_charts.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from eval.metrics import evaluate_predictions
from src.schema import ReceiptExtraction
from src.visualizer import draw_grounded_boxes


def _apply_minimal_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def plot_accuracy_by_field(summary: dict[str, Any], output_path: Path) -> Path:
    """Generate 300 DPI grouped bar chart of Exact Match (%) and F1 (%) per field."""
    _apply_minimal_style()
    fields = summary["fields"]

    labels = ["Total Price", "Subtotal", "Tax", "Item Count", "JSON Validity", "Micro-F1"]
    exact_scores = [
        fields["total"]["exact_match_pct"],
        fields["subtotal"]["exact_match_pct"],
        fields["tax"]["exact_match_pct"],
        summary["item_count_exact_match_pct"],
        summary["json_validity_pct"],
        summary["micro_recall_pct"],
    ]
    f1_scores = [
        fields["total"]["f1_pct"],
        fields["subtotal"]["f1_pct"],
        fields["tax"]["f1_pct"],
        summary["item_count_exact_match_pct"],
        summary["json_validity_pct"],
        summary["micro_f1_pct"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    bars_em = ax.bar(
        x - width / 2,
        exact_scores,
        width,
        label="Exact Match / Recall (%)",
        color="#2563EB",
        edgecolor="none",
        zorder=3,
    )
    bars_f1 = ax.bar(
        x + width / 2,
        f1_scores,
        width,
        label="F1 Score (%)",
        color="#0D9488",
        edgecolor="none",
        zorder=3,
    )

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"CORD-v2 Receipt Extraction Performance (n = {summary['num_samples']})",
        fontsize=13,
        fontweight="bold",
        pad=32,
        loc="left",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)

    for bars in (bars_em, bars_f1):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=9.5,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_latency_distribution(records: list[dict[str, Any]], output_path: Path) -> Path:
    """Generate 300 DPI combined histogram + boxplot of per-sample VLM inference latency."""
    _apply_minimal_style()
    latencies = [float(r.get("elapsed_sec", 0.0)) for r in records if r.get("elapsed_sec") is not None]
    if not latencies:
        raise ValueError("No latency values found in predictions.")

    arr = np.array(latencies, dtype=float)
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    p95_v = float(np.percentile(arr, 95))

    fig, (ax_hist, ax_box) = plt.subplots(
        1,
        2,
        figsize=(9.2, 4.4),
        dpi=300,
        gridspec_kw={"width_ratios": [2.2, 1.0]},
    )

    bins = min(14, max(5, int(np.sqrt(len(arr)) * 2)))
    ax_hist.hist(
        arr,
        bins=bins,
        color="#3B82F6",
        alpha=0.82,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        zorder=3,
    )
    ax_hist.axvline(mean_v, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Mean: {mean_v:.2f}s", zorder=4)
    ax_hist.axvline(med_v, color="#059669", linestyle="-.", linewidth=1.6, label=f"Median: {med_v:.2f}s", zorder=4)
    ax_hist.set_xlabel("Inference Latency (seconds)", fontsize=10.5, fontweight="bold")
    ax_hist.set_ylabel("Number of Receipts", fontsize=10.5, fontweight="bold")
    ax_hist.set_title("Latency Histogram", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax_hist.yaxis.grid(True, zorder=0)
    ax_hist.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=9)

    bp = ax_box.boxplot(
        arr,
        orientation="vertical",
        widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": "#EFF6FF", "edgecolor": "#2563EB", "linewidth": 1.4},
        medianprops={"color": "#059669", "linewidth": 2.0},
        whiskerprops={"color": "#64748B", "linewidth": 1.2},
        capprops={"color": "#64748B", "linewidth": 1.2},
        flierprops={"marker": "o", "markersize": 5, "markerfacecolor": "#DC2626", "markeredgecolor": "none"},
    )
    _ = bp
    rng = np.random.default_rng(42)
    jitter = rng.normal(1.0, 0.04, size=len(arr))
    ax_box.scatter(jitter, arr, color="#1D4ED8", alpha=0.55, s=22, zorder=4)
    ax_box.set_xticks([1])
    ax_box.set_xticklabels([f"n = {len(arr)}\nP95 = {p95_v:.2f}s"], fontsize=9.5)
    ax_box.set_title("Spread & Outliers", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax_box.yaxis.grid(True, zorder=0)

    fig.suptitle(
        "Per-Receipt End-to-End Inference Latency (Qwen2.5-VL)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sample_grid(
    records: list[dict[str, Any]],
    output_path: Path,
    results_dir: Path,
) -> Path | None:
    """Generate 300 DPI 2x2 visual showcase of receipts with predicted bounding boxes."""
    _apply_minimal_style()
    candidates: list[tuple[dict[str, Any], Image.Image]] = []

    # Prioritize samples that have saved grounded images or source images + valid predictions
    prioritized = sorted(
        records,
        key=lambda r: (
            bool(r.get("grounded_image_path") or r.get("image_path")),
            bool(r.get("json_valid")),
            bool((r.get("verification") or {}).get("status") == "MATCH"),
        ),
        reverse=True,
    )

    for rec in prioritized:
        img: Image.Image | None = None
        grounded_rel = rec.get("grounded_image_path")
        raw_rel = rec.get("image_path")

        for rel in (raw_rel, grounded_rel):
            if not rel:
                continue
            p = Path(rel)
            if not p.is_absolute():
                p = results_dir / rel if (results_dir / rel).exists() else PROJECT_ROOT / rel
            if p.exists():
                loaded = Image.open(p).convert("RGB")
                if rel == raw_rel and rec.get("prediction"):
                    try:
                        ext = ReceiptExtraction.model_validate(rec["prediction"])
                        loaded = draw_grounded_boxes(loaded, ext, coord_space="pixel", show_values=True)
                    except Exception:
                        pass
                img = loaded
                break

        if img is not None:
            candidates.append((rec, img))
        if len(candidates) == 4:
            break

    if not candidates:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 11.5), dpi=300)
    axes_flat = axes.flatten()

    for idx, ax in enumerate(axes_flat):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#E2E8F0")
            spine.set_linewidth(1.0)

        if idx >= len(candidates):
            ax.axis("off")
            continue

        rec, img = candidates[idx]
        ax.imshow(img)

        gt_total = rec.get("ground_truth", {}).get("total") or "—"
        pred_total = ((rec.get("prediction") or {}).get("total") or {}).get("value") or "—"
        verif = (rec.get("verification") or {}).get("status", "INSUFFICIENT_DATA")
        elapsed = float(rec.get("elapsed_sec", 0.0))
        sample_id = rec.get("sample_id", idx)

        badge_color = "#059669" if verif == "MATCH" else ("#DC2626" if verif == "MISMATCH" else "#D97706")
        ax.set_title(
            f"CORD-v2 #{sample_id}  |  Pred: {pred_total}  (GT: {gt_total})\n"
            f"Arithmetic: {verif}  ·  Latency: {elapsed:.2f}s",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
            pad=8,
        )
        ax.text(
            0.02,
            0.02,
            f" {verif} ",
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": badge_color, "edgecolor": "none", "alpha": 0.92},
        )

    fig.suptitle(
        "Qualitative Showcase: Grounded Extraction on CORD-v2 Test Receipts",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_charts(
    predictions_path: Path,
    output_dir: Path,
) -> dict[str, str | None]:
    """Load predictions.json and render all 3 report-ready PNG charts."""
    with open(predictions_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    records = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload
    summary, _, _ = evaluate_predictions(records)

    output_dir.mkdir(parents=True, exist_ok=True)
    acc_path = plot_accuracy_by_field(summary, output_dir / "accuracy_by_field.png")
    lat_path = plot_latency_distribution(records, output_dir / "latency_distribution.png")
    grid_path = plot_sample_grid(records, output_dir / "sample_grid.png", results_dir=output_dir)

    return {
        "accuracy_by_field": str(acc_path),
        "latency_distribution": str(lat_path),
        "sample_grid": str(grid_path) if grid_path else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean 300 DPI evaluation charts from CORD-v2 results.")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval_results" / "predictions.json",
        help="Path to predictions.json",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval_results",
        help="Directory where PNG charts will be written",
    )
    args = parser.parse_args()
    outputs = generate_all_charts(args.predictions, args.output_dir)
    print("Generated charts:")
    for name, path in outputs.items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
