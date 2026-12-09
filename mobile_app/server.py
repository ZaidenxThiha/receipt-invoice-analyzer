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
from functools import lru_cache
from pathlib import Path
from typing import Any

import anyio
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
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

# Two models the customer can pick between on the scan screen.
#   local: Qwen2.5-VL-3B on the Mac (Ollama). On Vercel it is reached through the relay.
#   cloud: the API model in API_BASE_URL / MODEL_NAME (Qwen3-VL-Plus on Alibaba Cloud).
MODEL_CHOICES: dict[str, dict[str, str]] = {
    "local": {"label": "Qwen2.5-VL 3B", "sub": "On our Mac · free"},
    "cloud": {"label": "Qwen3-VL Plus", "sub": "Alibaba Cloud · fastest"},
}
# The amount-column re-read fixes row misalignment from the 3B model. It costs a second
# model call, so the cloud model skips it unless MOBILE_CLOUD_REVIEW=1.
_LOCAL_API_BASE_URL = os.getenv("LOCAL_API_BASE_URL", "http://127.0.0.1:11434/v1").strip()
_LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "qwen2.5vl:3b").strip()

_engine_lock = threading.Lock()
_engines: dict[str, VLMEngine] = {}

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


def _relay_configured() -> bool:
    return bool(os.getenv("RECEIPTLENS_RELAY_URL", "").strip())


def _model_available(choice: str) -> bool:
    if choice == "local":
        # On Vercel the Mac model is only reachable through the relay.
        return _relay_configured() or not os.getenv("VERCEL")
    if choice == "cloud":
        return bool(_inference_key())
    return False


def _default_model() -> str:
    wanted = os.getenv("MOBILE_DEFAULT_MODEL", "").strip().lower()
    if wanted in MODEL_CHOICES and _model_available(wanted):
        return wanted
    # The Mac answers relayed requests that carry no choice, so off Vercel prefer the Mac model.
    order = ("cloud", "local") if os.getenv("VERCEL") else ("local", "cloud")
    return next((choice for choice in order if _model_available(choice)), order[0])


def _requested_model(request: Request) -> str:
    choice = request.query_params.get("model", "").strip().lower()
    if choice in MODEL_CHOICES and _model_available(choice):
        return choice
    return _default_model()


def _models_payload() -> list[dict[str, Any]]:
    return [
        {"id": key, **meta, "available": _model_available(key)}
        for key, meta in MODEL_CHOICES.items()
    ]


def _get_engine(choice: str = "local") -> VLMEngine:
    with _engine_lock:
        if choice not in _engines:
            cfg = get_default_config()
            if choice == "local" and _SERVER_BACKEND == "local":
                backend = "local"
                cfg.min_pixels, cfg.max_pixels = RESOLUTION_PRESETS.get(
                    _SERVER_RESOLUTION,
                    (cfg.min_pixels, cfg.max_pixels),
                )
            elif choice == "local":
                backend = "api"
                cfg.api_base_url = _LOCAL_API_BASE_URL
                cfg.api_model_name = _LOCAL_MODEL_NAME
                cfg.api_key = ""
                cfg.api_coord_space = "pixel"
            else:
                backend = "gwai" if _SERVER_BACKEND == "gwai" else "api"
                cfg.api_key = _inference_key()
            engine = VLMEngine(backend=backend, config=cfg)  # type: ignore[arg-type]
            if backend == "local":
                engine.warmup()
            _engines[choice] = engine
        return _engines[choice]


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
                "url": f"/api/samples/{path.name}?w={SAMPLE_PREVIEW_WIDTH}",
                "thumb_url": f"/api/samples/{path.name}?w={SAMPLE_THUMB_WIDTH}",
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


async def api_status(_request: Request) -> Response:
    models = _models_payload()
    return JSONResponse(
        {
            "ready": any(model["available"] for model in models),
            "warm": bool(_engines),
            "models": models,
            "default_model": _default_model(),
            "starter_questions": CUSTOMER_STARTER_QUESTIONS,
        }
    )


async def api_samples(_request: Request) -> JSONResponse:
    return JSONResponse({"samples": _list_examples()})


@lru_cache(maxsize=32)
def _sample_preview(path: str, width: int) -> bytes:
    """A small JPEG of an example receipt; the full file is only needed for scanning."""
    image = open_oriented_image(path)
    if image.width > width:
        image = image.resize((width, max(1, round(image.height * width / image.width))), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80, optimize=True, progressive=True)
    return buf.getvalue()


async def api_sample_file(request: Request) -> Response:
    safe_name = Path(request.path_params["filename"]).name
    target = (REAL_SAMPLES_DIR / safe_name).resolve()
    if not target.exists() or target.parent != REAL_SAMPLES_DIR.resolve():
        return JSONResponse({"error": "Receipt example not found."}, status_code=404)
    width = request.query_params.get("w", "")
    if width.isdigit():
        size = min(max(int(width), 120), 1200)
        data = await anyio.to_thread.run_sync(_sample_preview, str(target), size)
        return Response(data, media_type="image/jpeg")
    return FileResponse(target)


async def api_scan(request: Request) -> Response:
    """Scan a customer receipt photo and return itemized data, bill verification, and highlighted image."""
    choice = _requested_model(request)
    if choice == "local":
        relayed = await cloud_forward(request)
        if relayed is not None:
            return relayed
    trace = ScanTrace(choice)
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
    # The phone already holds the photo it uploaded, so it can skip ~300 KB in the reply.
    client_has_photo = str(form.get("client_image", "") or "") == "1"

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

    if not _model_available(choice):
        return rejected("This model is not available right now. Choose the other model.", 503)

    trace.event("prepared", width=image.width, height=image.height)

    def _run_scan() -> dict[str, Any]:
        engine = _get_engine(choice)
        trace.event("inference")
        result = engine.extract(image)
        trace.event("extracted", "readable" if result.extraction else "unreadable", **result.metrics)
        verification = verify_receipt(result.extraction) if result.extraction else None

        verification_metrics = {}
        if (
            verification and verification.status == "MISMATCH" and result.extraction
            and result.extraction.currency == "VND"
            and result.extraction.items
            and (choice == "local" or os.getenv("MOBILE_CLOUD_REVIEW") == "1")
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
            grounded_data_url = _pil_to_data_url(grounded_img, max_side=1000, quality=82)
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
            "model": choice,
            "model_label": MODEL_CHOICES[choice]["label"],
            "ok": result.json_valid and ext_dict is not None,
            "error": None if result.json_valid else "We could not read this receipt clearly. Try taking a brighter, straighter photo.",
            "elapsed_sec": result.elapsed_sec,
            "extraction": display_extraction,
            "item_categories": ITEM_CATEGORIES,
            "verification": verification.model_dump() if verification else None,
            "grounded_count": grounded_count,
            "legend": legend,
            "original_image": None if client_has_photo and upload is not None
            else _pil_to_data_url(image, max_side=1000, quality=84),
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
    choice = _requested_model(request)
    if choice == "local":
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

    if not _model_available(choice):
        return JSONResponse({"error": "This model is not available right now."}, status_code=503)

    def _run_ask() -> dict[str, Any]:
        engine = _get_engine(choice)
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


SAMPLE_PREVIEW_WIDTH = 720
SAMPLE_THUMB_WIDTH = 160

# Vercel's CDN caches a function response that sets s-maxage, and every deploy starts
# with an empty cache, so these files are served from the edge instead of Python.
_EDGE_CACHE = "public, max-age=0, s-maxage=86400, stale-while-revalidate=604800"
_BROWSER_AND_EDGE_CACHE = "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800"


def _cache_policy(path: str) -> str | None:
    if path.startswith("/api/samples/"):
        return _BROWSER_AND_EDGE_CACHE      # example images never change within a deploy
    if path in ("/", "/sw.js", "/manifest.webmanifest", "/api/samples") or path.startswith("/static/"):
        return _EDGE_CACHE                  # browsers revalidate, so a new deploy shows at once
    return None


async def _add_cache_headers(request: Request, call_next):
    response = await call_next(request)
    policy = _cache_policy(request.url.path)
    if request.method == "GET" and response.status_code == 200 and policy:
        response.headers["Cache-Control"] = policy
    return response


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
    app.add_middleware(BaseHTTPMiddleware, dispatch=_add_cache_headers)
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
        _get_engine("local")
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
