"""Local-only ReceiptLens dashboard."""

import asyncio
import json
import os
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from mobile_app.telemetry import connect, operational_metrics

ASSETS = Path(__file__).with_name("dashboard_static")
COMPARE_MODELS = ("local", "cloud")
MAX_UPLOAD = 4_000_000


def scanner_url() -> str:
    return os.getenv("RECEIPTLENS_SCANNER_URL", "http://127.0.0.1:8000").rstrip("/")


async def index(_request: Request) -> FileResponse:
    # Always revalidate, so a browser never mixes a new page with an older script or style.
    return FileResponse(ASSETS / "index.html", headers={"Cache-Control": "no-cache"})


async def events(_request: Request) -> JSONResponse:
    path = os.environ["RECEIPTLENS_TELEMETRY_DB"]
    with closing(connect(path)) as db:
        rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 2400").fetchall()
    data = []
    for row in reversed(rows):
        event = dict(row)
        try:
            event["metrics"] = operational_metrics(json.loads(event["metrics"]))
        except (TypeError, ValueError):
            event["metrics"] = {}
        data.append(event)
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


async def samples(_request: Request) -> JSONResponse:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{scanner_url()}/api/samples")
        return JSONResponse(response.json(), headers={"Cache-Control": "no-store"})
    except (httpx.HTTPError, ValueError):
        return JSONResponse({"samples": []})


def summarize_scan(model: str, data: Any, wall_sec: float, status_code: int) -> dict[str, Any]:
    """The fields the side-by-side view needs from one scanner response."""
    if not isinstance(data, dict):
        data = {}
    extraction = data.get("extraction") or {}
    verification = data.get("verification") or {}
    checks = verification.get("checks") or []
    field = lambda name: (extraction.get(name) or {}).get("value")  # noqa: E731
    return {
        "model": model,
        "model_label": data.get("model_label") or model,
        "ok": bool(data.get("ok")) and status_code == 200,
        "error": data.get("error") or (None if status_code == 200 else f"Scanner returned {status_code}"),
        "wall_sec": round(wall_sec, 2),
        "elapsed_sec": data.get("elapsed_sec"),
        "merchant": field("merchant"),
        "date": field("date"),
        "total": field("total"),
        "currency": extraction.get("currency"),
        "items": [
            {"name": item.get("name"), "qty": item.get("qty"), "total_price": item.get("total_price")}
            for item in extraction.get("items") or []
        ],
        "status": verification.get("status"),
        "checks_passed": sum(bool(check.get("passed")) for check in checks),
        "checks_total": len(checks),
        "grounded_count": data.get("grounded_count"),
        "grounded_image": data.get("grounded_image") or data.get("original_image"),
    }


async def _scan_with(client: httpx.AsyncClient, model: str, photo: tuple[str, bytes, str] | None,
                     sample: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = await client.post(
            f"{scanner_url()}/api/scan",
            params={"model": model},
            files={"image": photo} if photo else None,
            data=None if photo else {"sample_name": sample},
        )
        try:
            data = response.json()
        except ValueError:
            data = {}
        return summarize_scan(model, data, time.perf_counter() - started, response.status_code)
    except httpx.HTTPError:
        return summarize_scan(model, {"error": "The scanner did not answer."}, time.perf_counter() - started, 503)


async def compare(request: Request) -> JSONResponse:
    """Scan one photo with both models; both runs also land in the event log."""
    try:
        form = await request.form()
    except Exception:
        return JSONResponse({"error": "Could not read the photo."}, status_code=400)
    upload = form.get("image")
    sample = str(form.get("sample_name") or "").strip()
    photo = None
    if upload is not None and hasattr(upload, "read"):
        raw = await upload.read(MAX_UPLOAD + 1)
        await upload.close()
        if len(raw) > MAX_UPLOAD:
            return JSONResponse({"error": "Choose a photo smaller than 4 MB."}, status_code=413)
        if raw:
            photo = (upload.filename or "receipt.jpg", raw, upload.content_type or "image/jpeg")
    if photo is None and not sample:
        return JSONResponse({"error": "Choose a photo or an example receipt."}, status_code=400)
    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=5)) as client:
        results = await asyncio.gather(*(_scan_with(client, model, photo, sample) for model in COMPARE_MODELS))
    return JSONResponse({"results": results}, headers={"Cache-Control": "no-store"})


app = Starlette(routes=[
    Route("/", index),
    Route("/events", events),
    Route("/samples", samples),
    Route("/compare", compare, methods=["POST"]),
    Mount("/assets", StaticFiles(directory=ASSETS)),
])
