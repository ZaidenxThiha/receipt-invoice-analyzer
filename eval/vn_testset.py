"""Vietnamese receipt test set: add photos, draft labels, score a model, compare runs.

    python eval/vn_testset.py add ~/Desktop/receipts/*.jpg --tags thermal,crumpled
    python eval/vn_testset.py draft --backend api        # model pre-fills unverified labels
    python eval/vn_testset.py status
    python eval/vn_testset.py run --backend api --name qwen7b-api
    python eval/vn_testset.py compare qwen7b-api qwen3b-lora

Labels live in data/vn_testset/labels/<id>.json; only labels with "verified": true are scored.
See data/vn_testset/README.md for the label format and labelling rules.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from eval.vn_metrics import AMOUNT_FIELDS, SCALAR_FIELDS, score_sample, summarize  # noqa: E402
from src.amounts import parse_amount  # noqa: E402
from src.image_io import open_oriented_image  # noqa: E402

TESTSET_DIR = PROJECT_ROOT / "data" / "vn_testset"
IMAGES_DIR = TESTSET_DIR / "images"
LABELS_DIR = TESTSET_DIR / "labels"
RESULTS_DIR = PROJECT_ROOT / "data" / "eval_results" / "vn_testset"


# ---------------------------------------------------------------------------
# Label files
# ---------------------------------------------------------------------------


def empty_label(sample_id: str, image_name: str, tags: list[str]) -> dict[str, Any]:
    return {
        "id": sample_id,
        "image": image_name,
        "verified": False,
        "tags": tags,
        "currency": "VND",
        "merchant": None,
        "date": None,
        "items": [],
        "subtotal": None,
        "tax": None,
        "discount": None,
        "total": None,
        "notes": "",
    }


def load_labels(verified_only: bool = False) -> list[dict[str, Any]]:
    labels = []
    for path in sorted(LABELS_DIR.glob("*.json")):
        label = json.loads(path.read_text(encoding="utf-8"))
        if not verified_only or label.get("verified"):
            labels.append(label)
    return labels


def save_label(label: dict[str, Any]) -> None:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    path = LABELS_DIR / f"{label['id']}.json"
    path.write_text(json.dumps(label, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _next_id() -> str:
    taken = {p.stem for p in LABELS_DIR.glob("vn_*.json")} | {p.stem for p in IMAGES_DIR.glob("vn_*")}
    n = 1
    while f"vn_{n:03d}" in taken:
        n += 1
    return f"vn_{n:03d}"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_add(args: argparse.Namespace) -> None:
    """Copy photos in upright, as JPEG without EXIF (drops GPS and camera metadata)."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    for src in args.images:
        sample_id = _next_id()
        image = open_oriented_image(Path(src).expanduser())
        name = f"{sample_id}.jpg"
        image.save(IMAGES_DIR / name, format="JPEG", quality=95)
        save_label(empty_label(sample_id, name, tags))
        print(f"added {sample_id}  <- {src}")


def cmd_redact(args: argparse.Namespace) -> None:
    """Black out a region given as fractions of width/height, e.g. a customer name line."""
    label = json.loads((LABELS_DIR / f"{args.id}.json").read_text(encoding="utf-8"))
    path = IMAGES_DIR / label["image"]
    image = Image.open(path).convert("RGB")
    w, h = image.size
    box = (args.x1 * w, args.y1 * h, args.x2 * w, args.y2 * h)
    ImageDraw.Draw(image).rectangle(box, fill=(0, 0, 0))
    image.save(path, format="JPEG", quality=95)
    print(f"redacted {args.id} at {tuple(round(v) for v in box)}")


def _make_engine(args: argparse.Namespace):
    from src.config import get_default_config
    from src.vlm_engine import VLMEngine

    cfg = get_default_config()
    if args.backend == "gwai":
        cfg.api_key = os.getenv("GWAI_API_KEY") or cfg.api_key
    if args.model:
        if args.backend == "local":
            cfg.local_model_id = args.model
        else:
            cfg.api_model_name = args.model
    if args.max_pixels:
        cfg.max_pixels = args.max_pixels
    engine = VLMEngine(backend=args.backend, config=cfg)
    engine.warmup()
    return engine


def _predict(engine, image: Image.Image, app_pipeline: bool) -> tuple[Any, float]:
    """Extract like the mobile app does: one read, plus the amount re-read on a VND mismatch."""
    from mobile_app.item_review import review_line_amounts
    from src.verifier import verify_receipt

    started = time.perf_counter()
    result = engine.extract(image)
    if app_pipeline and result.extraction is not None and result.extraction.currency == "VND":
        if result.extraction.items and verify_receipt(result.extraction).status == "MISMATCH":
            result.extraction = review_line_amounts(engine, image, result.extraction)
    return result, round(time.perf_counter() - started, 3)


def _plain_amount(field: Any) -> int | float | None:
    value = parse_amount(field.value if field is not None else None, "VND", strict=True)
    if value is None:
        return None
    return int(value) if float(value).is_integer() else value


def cmd_draft(args: argparse.Namespace) -> None:
    """Pre-fill unverified labels from the model so labelling is correcting, not typing."""
    targets = [l for l in load_labels() if not l.get("verified") and (args.force or not l.get("items"))]
    if not targets:
        print("Nothing to draft: every label is verified or already has items (use --force).")
        return
    engine = _make_engine(args)
    for label in targets:
        image = Image.open(IMAGES_DIR / label["image"]).convert("RGB")
        result, elapsed = _predict(engine, image, app_pipeline=True)
        ex = result.extraction
        if ex is None:
            print(f"{label['id']}: model output unreadable ({result.error})")
            continue
        label.update(
            currency=ex.currency or "VND",
            merchant=ex.merchant.value,
            date=ex.date.value,
            items=[
                {
                    "name": it.name,
                    "qty": int(it.qty) if it.qty is not None and float(it.qty).is_integer() else it.qty,
                    "total_price": int(it.total_price) if it.total_price is not None else None,
                }
                for it in ex.items
            ],
            **{f: _plain_amount(getattr(ex, f)) for f in AMOUNT_FIELDS},
            verified=False,
            notes=(label.get("notes") or "") + f" [drafted by {engine.model_name} — check every row]".strip(),
        )
        save_label(label)
        print(f"{label['id']}: drafted {len(ex.items)} items in {elapsed:.1f}s")


def cmd_status(_args: argparse.Namespace) -> None:
    labels = load_labels()
    verified = [l for l in labels if l.get("verified")]
    tags: dict[str, int] = {}
    for l in verified:
        for t in l.get("tags") or []:
            tags[t] = tags.get(t, 0) + 1
    print(f"{len(labels)} receipts, {len(verified)} verified, {len(labels) - len(verified)} to check")
    print(f"verified line items: {sum(len(l.get('items') or []) for l in verified)}")
    if tags:
        print("tags: " + ", ".join(f"{k}={v}" for k, v in sorted(tags.items())))
    for l in labels:
        if not l.get("verified"):
            print(f"  to check: {l['id']}  ({len(l.get('items') or [])} items drafted)")


def cmd_run(args: argparse.Namespace) -> None:
    labels = load_labels(verified_only=True)
    if not labels:
        sys.exit("No verified labels yet. Label some receipts and set \"verified\": true.")
    engine = _make_engine(args)
    name = args.name or f"{datetime.now():%Y%m%d-%H%M}-{engine.model_name.split('/')[-1]}"
    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, latencies, records = [], [], []
    for label in labels:
        image = Image.open(IMAGES_DIR / label["image"]).convert("RGB")
        result, elapsed = _predict(engine, image, app_pipeline=not args.no_review)
        pred = result.extraction.model_dump() if result.extraction else None
        row = score_sample(label, pred)
        row["elapsed_sec"] = elapsed
        rows.append(row)
        latencies.append(elapsed)
        records.append({"id": label["id"], "prediction": pred, "raw_text": result.raw_text,
                        "error": result.error, "elapsed_sec": elapsed})
        wrong = [f for f in SCALAR_FIELDS if not row[f"{f}_ok"]]
        print(f"{label['id']}: items {row['item_tp']}/{row['gt_items']} matched "
              f"({row['pred_items']} predicted) | wrong fields: {', '.join(wrong) or '-'} | {elapsed:.1f}s")

    summary = summarize(rows, latencies)
    summary.update(
        run=name, model=engine.model_name, backend=args.backend,
        review_step=not args.no_review, max_pixels=args.max_pixels,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        by_tag=_by_tag(labels, rows),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "predictions.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "per_receipt.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _print_summary(summary)
    print(f"\nSaved to {out_dir}")


def _by_tag(labels: list[dict], rows: list[dict]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict]] = {}
    for label, row in zip(labels, rows):
        for tag in label.get("tags") or []:
            groups.setdefault(tag, []).append(row)
    return {
        tag: {
            "receipts": len(rs),
            "receipt_fully_correct_pct": round(100 * sum(r["receipt_ok"] for r in rs) / len(rs), 2),
            "items_all_correct_pct": round(100 * sum(r["items_ok"] for r in rs) / len(rs), 2),
        }
        for tag, rs in sorted(groups.items())
    }


_HEADLINE = [
    ("receipt_fully_correct_pct", "Receipt fully correct %"),
    ("items_all_correct_pct", "All items correct %"),
    ("item_f1_pct", "Item F1 % (name+amount)"),
    ("item_amount_f1_pct", "Item amount F1 %"),
    ("item_name_exact_pct", "Item name exact (accents) %"),
    ("item_count_exact_pct", "Item count exact %"),
    ("latency_mean_sec", "Latency mean s"),
    ("latency_p95_sec", "Latency p95 s"),
]


def _print_summary(s: dict[str, Any]) -> None:
    print(f"\n{s['receipts']} receipts | {s.get('model', '')}")
    for key, title in _HEADLINE:
        print(f"  {title:<30} {s[key]:>8}")
    for field, value in s["fields_pct"].items():
        print(f"  {field + ' correct %':<30} {value:>8}")


def cmd_compare(args: argparse.Namespace) -> None:
    a, b = (json.loads((RESULTS_DIR / n / "summary.json").read_text(encoding="utf-8")) for n in (args.a, args.b))
    if a["receipts"] != b["receipts"]:
        print(f"warning: runs scored different numbers of receipts ({a['receipts']} vs {b['receipts']})")
    print(f"{'metric':<32}{args.a:>16}{args.b:>16}{'change':>10}")
    rows = [(t, a[k], b[k]) for k, t in _HEADLINE]
    rows += [(f"{f} correct %", a["fields_pct"][f], b["fields_pct"][f]) for f in SCALAR_FIELDS]
    for title, x, y in rows:
        print(f"{title:<32}{x:>16}{y:>16}{y - x:>+10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add", help="copy receipt photos into the test set")
    p.add_argument("images", nargs="+")
    p.add_argument("--tags", help="comma-separated, e.g. thermal,crumpled,handwritten")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("redact", help="black out a region (fractions 0-1 of width/height)")
    p.add_argument("id")
    for coord in ("x1", "y1", "x2", "y2"):
        p.add_argument(coord, type=float)
    p.set_defaults(func=cmd_redact)

    for cmd, func, helptext in (("draft", cmd_draft, "pre-fill unverified labels with the model"),
                                ("run", cmd_run, "score a model on verified labels")):
        p = sub.add_parser(cmd, help=helptext)
        p.add_argument("--backend", choices=["local", "api", "gwai"], default="api")
        p.add_argument("--model", help="override the local model id or API model name")
        p.add_argument("--max_pixels", type=int)
        p.set_defaults(func=func)
    sub.choices["draft"].add_argument("--force", action="store_true", help="redraft labels that have items")
    sub.choices["run"].add_argument("--name", help="results folder name under data/eval_results/vn_testset")
    sub.choices["run"].add_argument("--no-review", action="store_true", help="skip the amount re-read step")

    p = sub.add_parser("status", help="count verified and unverified labels")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("compare", help="compare two runs")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
