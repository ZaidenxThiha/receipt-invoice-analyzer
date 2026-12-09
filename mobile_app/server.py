"""Customer-facing Mobile Web App (PWA) backend powered by Starlette & Qwen2.5-VL.

The laptop owner starts this server once (locally on MPS/CUDA/CPU, or via --backend api).
Customers simply open the mobile web app on their phone with zero configuration UI.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import socket
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import anyio
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from mobile_app.item_review import grouped_items, review_line_amounts
from mobile_app.relay import cloud_forward
from mobile_app.telemetry import ScanTrace
from src.config import (
    REAL_SAMPLES_DIR,
    RESOLUTION_PRESETS,
    detect_device,
    get_default_config,
    get_device_display_name,
)
from src.image_io import open_oriented_image
from src.item_categories import ITEM_CATEGORIES, categorize_item
from src.schema import ReceiptExtraction
from src.verifier import verify_receipt
from src.visualizer import count_grounded_fields, draw_grounded_boxes, get_field_legend
from src.vlm_engine import VLMEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Customer-friendly labels for built-in example receipts (no developer jargon)
_EXAMPLE_METADATA: dict[str, dict[str, str]] = {
    "01_vn_highlands_coffee.png": {"label": "Highlands Coffee", "sub": "Coffee · VND"},
    "02_en_blue_bottle_bistro.png": {"label": "Blue Bottle Bistro", "sub": "Dining · USD"},
    "03_vn_winmart_supermarket.png": {"label": "WinMart+ Saigon", "sub": "Groceries · VND"},
    "04_en_audit_mismatch_demo.png": {"label": "Metro Tech Supplies", "sub": "Electronics · USD"},
    "05_cord_real_receipt_01.jpg": {"label": "Cinema Ticket", "sub": "Photo · IDR"},
    "06_cord_real_receipt_02.jpg": {"label": "Tea & Drinks", "sub": "Photo · IDR"},
}

CUSTOMER_STARTER_QUESTIONS: list[str] = [
    "What was the most expensive item?",
    "How much was the tax?",
    "Does the bill math add up?",
]

# Server-side runtime settings (set once on the laptop, never exposed to customers)
_SERVER_BACKEND = os.getenv("MOBILE_BACKEND", "api" if os.getenv("VERCEL") else "local").strip().lower()
_SERVER_RESOLUTION = os.getenv("MOBILE_RESOLUTION", "Balanced (1024 tokens)").strip()

_engine_lock = threading.Lock()
_cached_engine: VLMEngine | None = None

_MAX_SCAN_CACHE = 24
_MAX_UPLOAD_BYTES = 4_000_000
_scan_cache: OrderedDict[str, tuple[Image.Image, dict[str, Any] | None]] = OrderedDict()


def _get_lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return None


def _pil_to_data_url(image: Image.Image, max_side: int = 1200, quality: int = 86) -> str:
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _open_oriented_image(raw_bytes: bytes) -> Image.Image:
    """Open uploaded phone photos while respecting EXIF camera orientation."""
    return open_oriented_image(raw_bytes)


def _inference_key() -> str:
    if _SERVER_BACKEND == "gwai":
        return os.getenv("GWAI_API_KEY", "").strip()
    return (os.getenv("API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "").strip()


def _get_engine() -> VLMEngine:
    global _cached_engine
    with _engine_lock:
        if _cached_engine is None:
            cfg = get_default_config()
            if _SERVER_BACKEND in {"api", "gwai"}:
                cfg.api_key = _inference_key()
            if _SERVER_BACKEND == "local":
                min_px, max_px = RESOLUTION_PRESETS.get(
                    _SERVER_RESOLUTION,
                    (cfg.min_pixels, cfg.max_pixels),
                )
                cfg.min_pixels = min_px
                cfg.max_pixels = max_px
            engine = VLMEngine(backend=_SERVER_BACKEND, config=cfg)  # type: ignore[arg-type]
            if _SERVER_BACKEND == "local":
                engine.warmup()
            _cached_engine = engine
        return _cached_engine


def _store_scan(scan_id: str, image: Image.Image, extraction: dict[str, Any] | None) -> None:
    _scan_cache[scan_id] = (image, extraction)
    _scan_cache.move_to_end(scan_id)
    while len(_scan_cache) > _MAX_SCAN_CACHE:
        _scan_cache.popitem(last=False)


def _list_examples() -> list[dict[str, str]]:
    if not REAL_SAMPLES_DIR.exists():
        return []
    items: list[dict[str, str]] = []
    for path in sorted(REAL_SAMPLES_DIR.iterdir()):
        if path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
            continue
        meta = _EXAMPLE_METADATA.get(path.name)
        label = meta["label"] if meta else path.stem.replace("_", " ").title()
        sub = meta["sub"] if meta else "Receipt"
        items.append(
            {
                "filename": path.name,
                "label": label,
                "sub": sub,
                "url": f"/api/samples/{path.name}",
            }
        )
    return items


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


async def index_page(_request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def manifest_file(_request: Request) -> FileResponse:
    return FileResponse(
        STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
    )


async def service_worker_file(_request: Request) -> FileResponse:
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


async def api_status(request: Request) -> Response:
    relayed = await cloud_forward(request)
    if relayed is not None:
        return relayed
    return JSONResponse(
        {
            "ready": not os.getenv("VERCEL") or bool(_inference_key()),
            "warm": _cached_engine is not None,
            "starter_questions": CUSTOMER_STARTER_QUESTIONS,
        }
    )


async def api_samples(_request: Request) -> JSONResponse:
    return JSONResponse({"samples": _list_examples()})


async def api_sample_file(request: Request) -> FileResponse | JSONResponse:
    safe_name = Path(request.path_params["filename"]).name
    target = (REAL_SAMPLES_DIR / safe_name).resolve()
    if not target.exists() or target.parent != REAL_SAMPLES_DIR.resolve():
        return JSONResponse({"error": "Receipt example not found."}, status_code=404)
    return FileResponse(target)


async def api_scan(request: Request) -> Response:
    """Scan a customer receipt photo and return itemized data, bill verification, and highlighted image."""
    relayed = await cloud_forward(request)
    if relayed is not None:
        return relayed
    trace = ScanTrace()
    trace.event("received")

    def rejected(message: str, status_code: int) -> JSONResponse:
        trace.event("finished", "rejected")
        return JSONResponse({"error": message}, status_code=status_code)

    try:
        form = await request.form()
    except Exception:
        return rejected("Could not read uploaded photo.", 400)

    image: Image.Image | None = None
    source_name = "receipt.jpg"

    upload = form.get("image")
    sample_name = str(form.get("sample_name", "") or "").strip()

    if upload is not None and hasattr(upload, "read"):
        try:
            raw = await upload.read(_MAX_UPLOAD_BYTES + 1)
        finally:
            await upload.close()
        if len(raw) > _MAX_UPLOAD_BYTES:
            return rejected("Choose a photo smaller than 4 MB.", 413)
        if raw:
            try:
                image = _open_oriented_image(raw)
                source_name = getattr(upload, "filename", None) or "receipt.jpg"
            except Exception:
                return rejected("Unsupported photo format. Please use a JPG, PNG, or WEBP image.", 400)

    if image is None and sample_name:
        safe_name = Path(sample_name).name
        target = (REAL_SAMPLES_DIR / safe_name).resolve()
        if not target.exists() or target.parent != REAL_SAMPLES_DIR.resolve():
            return rejected("Selected receipt was not found.", 404)
        image = open_oriented_image(target)
        source_name = safe_name

    if image is None:
        return rejected("Please take a photo or choose a receipt first.", 400)

    if os.getenv("VERCEL") and not _inference_key():
        return rejected("Receipt scanning is temporarily unavailable.", 503)

    trace.event("prepared", width=image.width, height=image.height)

    def _run_scan() -> dict[str, Any]:
        engine = _get_engine()
        trace.event("inference")
        result = engine.extract(image)
        trace.event("extracted", "readable" if result.extraction else "unreadable", **result.metrics)
        verification = verify_receipt(result.extraction) if result.extraction else None

        verification_metrics = {}
        if (
            verification and verification.status == "MISMATCH" and result.extraction
            and result.extraction.currency == "VND"
            and result.extraction.items
        ):
            trace.event("review")
            reviewed = review_line_amounts(engine, image, result.extraction)
            verification_metrics["review_accepted"] = int(reviewed is not result.extraction)
            result.extraction = reviewed
            verification = verify_receipt(result.extraction)
        if verification:
            verification_metrics.update(
                checks_passed=sum(check.passed for check in verification.checks),
                checks_total=len(verification.checks),
            )
        trace.event("verified", verification.status if verification else "", **verification_metrics)

        grounded_data_url: str | None = None
        legend: list[dict[str, str]] = []
        grounded_count = 0

        if result.extraction is not None:
            grounded_img = draw_grounded_boxes(
                image,
                result.extraction,
                coord_space="pixel",
                show_values=True,
            )
            grounded_data_url = _pil_to_data_url(grounded_img, max_side=1100, quality=88)
            legend = get_field_legend(result.extraction)
            grounded_count = count_grounded_fields(result.extraction)

        scan_id = uuid.uuid4().hex[:12]
        ext_dict = result.extraction.model_dump() if result.extraction else None
        _store_scan(scan_id, image, ext_dict)

        display_extraction = ext_dict
        if result.extraction and ext_dict:
            display_extraction = {**ext_dict, "items": [
                {**row.model_dump(), "category": categorize_item(row.name)}
                for row in grouped_items(result.extraction.items)
            ]}
            field_presence = {
                f"has_{field}": int(bool(getattr(result.extraction, field).value))
                for field in ("merchant", "date", "subtotal", "tax", "total")
            }
            trace.event(
                "rendered", str(grounded_count), rows=len(result.extraction.items),
                grouped_rows=len(display_extraction["items"]), grounded_fields=grounded_count,
                **field_presence,
            )
        else:
            trace.event("rendered", "0")

        return {
            "scan_id": scan_id,
            "source_name": source_name,
            "ok": result.json_valid and ext_dict is not None,
            "error": None if result.json_valid else "We could not read this receipt clearly. Try taking a brighter, straighter photo.",
            "elapsed_sec": result.elapsed_sec,
            "extraction": display_extraction,
            "item_categories": ITEM_CATEGORIES,
            "verification": verification.model_dump() if verification else None,
            "grounded_count": grounded_count,
            "legend": legend,
            "original_image": _pil_to_data_url(image, max_side=1100, quality=86),
            "thumbnail": _pil_to_data_url(image, max_side=240, quality=76),
            "grounded_image": grounded_data_url,
        }

    try:
        payload = await anyio.to_thread.run_sync(_run_scan)
        response = JSONResponse(payload)
        trace.event("finished", "completed" if payload["ok"] else "unreadable")
        return response
    except Exception:
        trace.event("finished", "error")
        return JSONResponse(
            {"error": "Unable to scan receipt right now."},
            status_code=500,
        )


async def api_ask(request: Request) -> Response:
    """Answer a customer follow-up question about their scanned receipt."""
    relayed = await cloud_forward(request)
    if relayed is not None:
        return relayed
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid request."}, status_code=400)

    question = str(body.get("question", "") or "").strip()
    if not question:
        return JSONResponse({"error": "Please enter a question."}, status_code=400)

    scan_id = str(body.get("scan_id", "") or "").strip()
    image_data_url = str(body.get("image_data_url", "") or "").strip()
    extraction_dict = body.get("extraction")
    history = body.get("history") or []

    image: Image.Image | None = None
    if scan_id and scan_id in _scan_cache:
        image, cached_ext = _scan_cache[scan_id]
        if extraction_dict is None:
            extraction_dict = cached_ext
    elif image_data_url.startswith("data:image") and "," in image_data_url:
        try:
            raw_b64 = image_data_url.split(",", 1)[1]
            image = _open_oriented_image(base64.b64decode(raw_b64))
        except Exception:
            image = None

    if image is None:
        return JSONResponse(
            {"error": "Please scan a receipt first before asking a question."},
            status_code=404,
        )

    if os.getenv("VERCEL") and not _inference_key():
        return JSONResponse({"error": "Receipt questions are temporarily unavailable."}, status_code=503)

    def _run_ask() -> dict[str, Any]:
        engine = _get_engine()
        ext_obj = (
            ReceiptExtraction.model_validate(extraction_dict)
            if isinstance(extraction_dict, dict)
            else None
        )
        answer, elapsed = engine.ask(
            image=image,
            extraction=ext_obj,
            question=question,
            history=history if isinstance(history, list) and history else None,
        )
        return {"answer": answer, "elapsed_sec": elapsed}

    try:
        payload = await anyio.to_thread.run_sync(_run_ask)
        return JSONResponse(payload)
    except Exception:
        return JSONResponse({"error": "Could not answer right now."}, status_code=500)


# ---------------------------------------------------------------------------
# App Factory & CLI Entrypoint
# ---------------------------------------------------------------------------


def create_app() -> Starlette:
    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/manifest.webmanifest", manifest_file, methods=["GET"]),
        Route("/sw.js", service_worker_file, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/samples", api_samples, methods=["GET"]),
        Route("/api/samples/{filename:str}", api_sample_file, methods=["GET"]),
        Route("/api/scan", api_scan, methods=["POST"]),
        Route("/api/ask", api_ask, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    app = Starlette(debug=False, routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()


def main() -> None:
    global _SERVER_BACKEND, _SERVER_RESOLUTION

    parser = argparse.ArgumentParser(description="Start the ReceiptLens customer mobile web app server.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--backend", choices=["local", "api", "gwai"], default=_SERVER_BACKEND, help="Model backend (default: local)")
    parser.add_argument(
        "--resolution",
        choices=list(RESOLUTION_PRESETS.keys()),
        default=_SERVER_RESOLUTION,
        help="Local VLM resolution budget",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Warm up the local Qwen2.5-VL model before accepting phone requests",
    )
    args = parser.parse_args()

    _SERVER_BACKEND = args.backend
    _SERVER_RESOLUTION = args.resolution

    if args.preload and _SERVER_BACKEND == "local":
        print("Warming up local Qwen2.5-VL model on", get_device_display_name(detect_device()), "...", flush=True)
        _get_engine()
        print("Model is warm and ready for instant phone scans.", flush=True)

    lan_ip = _get_lan_ip()
    print("\n" + "=" * 62)
    print("  ReceiptLens — Customer Mobile Web App")
    print("=" * 62)
    print(f"  This laptop : http://localhost:{args.port}")
    if lan_ip:
        print(f"  Your phone  : http://{lan_ip}:{args.port}")
    print(f"  Engine      : {_SERVER_BACKEND.upper()} ({get_device_display_name(detect_device())})")
    print("  Install PWA : Open on phone → Share → Add to Home Screen")
    print("=" * 62 + "\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
