"""Forward ReceiptLens inference to a protected, loopback-only Mac relay."""

import os
from secrets import compare_digest

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

MAX_BODY = 4_400_000
PATHS = ("/api/status", "/api/scan", "/api/ask")
MAC_APP = "http://127.0.0.1:8000"
capacity = anyio.CapacityLimiter(1)


def target_url(base_url: str, request: Request) -> str:
    """Same path and query (the query carries the customer's model choice)."""
    query = f"?{request.url.query}" if request.url.query else ""
    return f"{base_url.rstrip('/')}{request.url.path}{query}"


async def forward(request: Request, base_url: str, headers: dict[str, str]) -> Response:
    payload = bytearray()
    if request.method == "POST":
        async for chunk in request.stream():
            if len(payload) + len(chunk) > MAX_BODY:
                return JSONResponse({"error": "The request is too large."}, status_code=413)
            payload.extend(chunk)
        headers["Content-Type"] = request.headers.get("content-type", "application/octet-stream")
    try:
        timeout = httpx.Timeout(175, connect=5) if request.method == "POST" else httpx.Timeout(5)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.request(
                request.method, target_url(base_url, request),
                headers=headers, content=bytes(payload),
            )
    except httpx.RequestError:
        return JSONResponse({"error": "The receipt scanner is offline. Try again shortly."}, status_code=503)
    if not response.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse({"error": "The receipt scanner is offline. Try again shortly."}, status_code=503)
    return Response(
        content=response.content, status_code=response.status_code, media_type="application/json",
        headers={"Cache-Control": "no-store"},
    )


async def cloud_forward(request: Request) -> Response | None:
    url = os.getenv("RECEIPTLENS_RELAY_URL", "").strip()
    if not url:
        return None
    token = os.getenv("RECEIPTLENS_RELAY_TOKEN", "").strip()
    if not token or not url.startswith("https://"):
        return JSONResponse({"error": "The receipt scanner is unavailable."}, status_code=503)
    return await forward(request, url, {"Authorization": f"Bearer {token}"})


async def mac_forward(request: Request) -> Response:
    token = os.getenv("RECEIPTLENS_RELAY_TOKEN", "").strip()
    auth = request.headers.get("authorization", "").encode()
    if not token or not compare_digest(auth, f"Bearer {token}".encode()):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if request.method == "GET":
        return await forward(request, MAC_APP, {})
    try:
        capacity.acquire_nowait()
    except anyio.WouldBlock:
        return JSONResponse({"error": "Another receipt is processing. Try again shortly."}, status_code=429)
    try:
        return await forward(request, MAC_APP, {})
    finally:
        capacity.release()


app = Starlette(routes=[
    Route(path, mac_forward, methods=["GET"] if path == "/api/status" else ["POST"])
    for path in PATHS
])
