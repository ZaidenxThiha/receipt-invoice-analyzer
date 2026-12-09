"""Unit & integration tests for the customer-facing Mobile Web App (Starlette PWA)."""

from __future__ import annotations

import io
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from starlette.testclient import TestClient

from mobile_app import server as mobile_server
from mobile_app.dashboard import app as dashboard_app
from mobile_app.telemetry import ScanTrace
from src.schema import GroundedField, InferenceResult, LineItem, ReceiptExtraction
from src.vlm_engine import OpenAICompatBackend, VLMEngine


class _StubEngine:
    """Fast deterministic VLM stub for verifying /api/scan and /api/ask end-to-end."""

    model_name = "stub-qwen2.5-vl"

    def extract(self, image: Image.Image) -> InferenceResult:
        ext = ReceiptExtraction(
            merchant=GroundedField(value="Highlands Coffee", bbox_2d=[40, 20, 260, 50]),
            date=GroundedField(value="14/04/2026 09:42", bbox_2d=[40, 60, 260, 82]),
            currency="VND",
            items=[
                LineItem(name="Phin Sữa Đá (L)", qty=2, unit_price=45000, total_price=90000),
                LineItem(name="Trà Sen Vàng (M)", qty=1, unit_price=55000, total_price=55000),
            ],
            subtotal=GroundedField(value="145.000đ", bbox_2d=[40, 200, 260, 224]),
            tax=GroundedField(value="11.600đ", bbox_2d=[40, 230, 260, 254]),
            total=GroundedField(value="156.600đ", bbox_2d=[40, 265, 260, 295]),
            language="vi",
            payment_method="VietQR",
        )
        return InferenceResult(
            extraction=ext,
            raw_text="{}",
            elapsed_sec=0.12,
            backend="local",
            model_name=self.model_name,
            json_valid=True,
            image_size=image.size,
        )

    def ask(
        self,
        image: Image.Image,
        extraction: Any,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, float]:
        return f"The most expensive item is Phin Sữa Đá (L) at 90.000đ. (Q: {question})", 0.08


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(mobile_server, "_get_engine", lambda choice="local": _StubEngine())
    mobile_server._scan_cache.clear()
    return TestClient(mobile_server.create_app())


def test_pwa_shell_and_manifest_routes(client: TestClient) -> None:
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "ReceiptLens" in res_home.text
    assert 'capture="environment"' in res_home.text
    # Ensure zero developer configuration UI is rendered for customers
    assert "API Key" not in res_home.text
    assert "max_pixels" not in res_home.text

    res_manifest = client.get("/manifest.webmanifest")
    assert res_manifest.status_code == 200
    assert res_manifest.json()["display"] == "standalone"

    res_sw = client.get("/sw.js")
    assert res_sw.status_code == 200
    assert "receiptlens-shell" in res_sw.text


def test_status_and_samples_endpoints(client: TestClient) -> None:
    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    assert res_status.json()["ready"] is True

    res_samples = client.get("/api/samples")
    assert res_samples.status_code == 200
    samples = res_samples.json()["samples"]
    assert len(samples) >= 4

    # Fetch first sample image
    first_img = client.get(samples[0]["url"])
    assert first_img.status_code == 200
    assert first_img.headers["content-type"].startswith("image/")

    # Path traversal attempt must return 404
    traversal = client.get("/api/samples/..%2F..%2Frequirements.txt")
    assert traversal.status_code == 404


def test_scan_upload_and_followup_ask(client: TestClient) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (320, 480), color=(250, 250, 248)).save(buf, format="JPEG")
    buf.seek(0)

    res_scan = client.post(
        "/api/scan",
        files={"image": ("phone_photo.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert res_scan.status_code == 200
    payload = res_scan.json()
    assert payload["ok"] is True
    assert payload["extraction"]["merchant"]["value"] == "Highlands Coffee"
    assert [item["category"] for item in payload["extraction"]["items"]] == ["drinks", "drinks"]
    assert [item["total_price"] for item in payload["extraction"]["items"]] == [90000, 55000]
    assert payload["item_categories"]["drinks"] == "Drinks"
    assert payload["verification"]["status"] == "MATCH"
    assert payload["grounded_image"].startswith("data:image/jpeg;base64,")
    assert payload["grounded_count"] == 5

    # Follow-up question using scan_id
    res_ask = client.post(
        "/api/ask",
        json={
            "scan_id": payload["scan_id"],
            "question": "What was the most expensive item?",
        },
    )
    assert res_ask.status_code == 200
    assert "Phin Sữa Đá" in res_ask.json()["answer"]


def test_scan_rejects_empty_payload(client: TestClient) -> None:
    res = client.post("/api/scan", data={})
    assert res.status_code == 400


def test_dashboard_adds_metrics_without_rewriting_scan_history(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database = tmp_path / "events.db"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("""CREATE TABLE events (
            id INTEGER PRIMARY KEY, scan TEXT NOT NULL, stage TEXT NOT NULL,
            outcome TEXT NOT NULL, observed REAL NOT NULL, elapsed REAL NOT NULL
        )""")
        db.execute("INSERT INTO events VALUES (1, 'older', 'finished', 'completed', 1, 1)")
    monkeypatch.setenv("RECEIPTLENS_TELEMETRY_DB", str(database))

    ScanTrace().event("prepared", width=320, height=480, total=156600, request_ms=float("inf"))
    photo = io.BytesIO()
    Image.new("RGB", (320, 480)).save(photo, format="JPEG")
    assert client.post("/api/scan", files={"image": ("private-name.jpg", photo.getvalue(), "image/jpeg")}).json()["ok"]

    response = TestClient(dashboard_app).get("/events")
    events = response.json()
    assert events[0]["scan"] == "older"
    assert events[0]["metrics"] == {}
    assert events[0]["model"] == ""
    assert events[1]["metrics"] == {"width": 320, "height": 480}
    scan_events = {event["stage"]: event["metrics"] for event in events[2:]}
    assert scan_events["prepared"] == {"width": 320, "height": 480}
    assert scan_events["verified"]["checks_passed"] == scan_events["verified"]["checks_total"] == 3
    assert scan_events["rendered"] == {
        "rows": 2, "grouped_rows": 2, "grounded_fields": 5,
        "has_merchant": 1, "has_date": 1, "has_subtotal": 1, "has_tax": 1, "has_total": 1,
    }
    assert "private-name" not in response.text
    assert "Highlands Coffee" not in response.text
    assert {event["model"] for event in events[2:]} == {"local"}

    monkeypatch.setenv("API_KEY", "test-key")
    assert client.post("/api/scan?model=cloud", files={
        "image": ("photo.jpg", photo.getvalue(), "image/jpeg"),
    }).json()["ok"]
    cloud_events = TestClient(dashboard_app).get("/events").json()[len(events):]
    assert cloud_events[-1]["stage"] == "finished"
    assert {event["model"] for event in cloud_events} == {"cloud"}


def test_api_model_metrics_report_provider_usage_and_resized_input() -> None:
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"items":[]}'))],
        usage=SimpleNamespace(prompt_tokens=800, completion_tokens=40),
    )
    backend = OpenAICompatBackend(base_url="http://127.0.0.1:11434/v1")
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response)))
    engine = VLMEngine(custom_backend=backend)

    result = engine.extract(Image.new("RGB", (2048, 1024)))
    assert result.json_valid
    assert result.metrics["request_ms"] >= 0
    assert result.metrics["parse_ms"] >= 0
    # Fitted to the 1280-token budget on the 28 px patch grid, aspect ratio kept.
    assert result.metrics["input_width"] == 1400
    assert result.metrics["input_height"] == 700
    assert result.metrics["prompt_tokens"] == 800
    assert result.metrics["completion_tokens"] == 40

    response.usage = None
    result = engine.extract(Image.new("RGB", (16, 16)))
    assert "prompt_tokens" not in result.metrics
    assert "completion_tokens" not in result.metrics


# ---------------------------------------------------------------------------
# Model picker: local Qwen2.5-VL (Mac, via relay on Vercel) vs Qwen3-VL Plus API
# ---------------------------------------------------------------------------


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 96), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_scan_uses_the_requested_model(monkeypatch: pytest.MonkeyPatch) -> None:
    used: list[str] = []
    monkeypatch.setattr(mobile_server, "_get_engine", lambda choice="local": used.append(choice) or _StubEngine())
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("RECEIPTLENS_RELAY_URL", raising=False)
    monkeypatch.setenv("API_KEY", "test-key")
    client = TestClient(mobile_server.create_app())

    status = client.get("/api/status").json()
    assert [(m["id"], m["available"]) for m in status["models"]] == [("local", True), ("cloud", True)]
    assert status["default_model"] == "local"

    cloud = client.post("/api/scan?model=cloud", files={"image": ("r.png", _png_bytes(), "image/png")}).json()
    local = client.post("/api/scan", files={"image": ("r.png", _png_bytes(), "image/png")}).json()
    assert (cloud["model"], cloud["model_label"]) == ("cloud", "Qwen3-VL Plus")
    assert local["model"] == "local"
    client.post("/api/ask?model=cloud", json={"scan_id": cloud["scan_id"], "question": "Total?"})
    assert used == ["cloud", "local", "cloud"]


def test_on_vercel_local_goes_through_relay_and_cloud_runs_here(monkeypatch: pytest.MonkeyPatch) -> None:
    forwarded: list[str] = []

    async def fake_forward(request):
        forwarded.append(str(request.url.query))
        return mobile_server.JSONResponse({"ok": True, "model": "local"})

    monkeypatch.setattr(mobile_server, "cloud_forward", fake_forward)
    monkeypatch.setattr(mobile_server, "_get_engine", lambda choice="local": _StubEngine())
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("RECEIPTLENS_RELAY_URL", "https://relay.example.test")
    monkeypatch.setenv("API_KEY", "test-key")
    client = TestClient(mobile_server.create_app())

    assert client.get("/api/status").json()["default_model"] == "cloud"
    assert client.post("/api/scan?model=local", files={"image": ("r.png", _png_bytes(), "image/png")}).json() == {"ok": True, "model": "local"}
    cloud = client.post("/api/scan?model=cloud", files={"image": ("r.png", _png_bytes(), "image/png")}).json()
    assert cloud["model"] == "cloud" and forwarded == ["model=local"]


def test_unavailable_model_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mobile_server, "_get_engine", lambda choice="local": _StubEngine())
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("RECEIPTLENS_RELAY_URL", raising=False)
    monkeypatch.setenv("API_KEY", "test-key")
    client = TestClient(mobile_server.create_app())

    models = {m["id"]: m["available"] for m in client.get("/api/status").json()["models"]}
    assert models == {"local": False, "cloud": True}
    scan = client.post("/api/scan?model=local", files={"image": ("r.png", _png_bytes(), "image/png")}).json()
    assert scan["model"] == "cloud"


def test_relay_keeps_the_model_query() -> None:
    from mobile_app.relay import target_url

    request = SimpleNamespace(url=SimpleNamespace(path="/api/scan", query="model=local"))
    assert target_url("https://relay.example.test/", request) == "https://relay.example.test/api/scan?model=local"


def test_dashboard_compare_runs_both_models_on_the_same_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from mobile_app import dashboard

    seen: list[tuple[str, bytes]] = []

    def scanner(request: httpx.Request) -> httpx.Response:
        model = request.url.params["model"]
        seen.append((model, request.content))
        if model == "cloud":
            return httpx.Response(503, json={"error": "This model is not available right now."})
        return httpx.Response(200, json={
            "ok": True, "model_label": "Qwen2.5-VL 3B", "elapsed_sec": 9.1,
            "extraction": {"merchant": {"value": "PIPU"}, "total": {"value": "667,000 đ"}, "currency": "VND",
                           "items": [{"name": "TRÀ ĐÁ", "qty": 2, "total_price": 6000}]},
            "verification": {"status": "MATCH", "checks": [{"passed": True}, {"passed": False}]},
            "grounded_image": "data:image/jpeg;base64,AAAA",
        })

    real_client = httpx.AsyncClient
    monkeypatch.setattr(dashboard.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(scanner), **kw))
    client = TestClient(dashboard.app)
    data = client.post("/compare", files={"image": ("r.png", _png_bytes(), "image/png")}).json()

    local, cloud = data["results"]
    assert sorted(model for model, _ in seen) == ["cloud", "local"]
    photo = _png_bytes()
    assert all(photo in body for _, body in seen)        # the same photo went to both
    assert (local["ok"], local["total"], local["status"], local["checks_passed"], local["checks_total"]) == (
        True, "667,000 đ", "MATCH", 1, 2)
    assert local["items"] == [{"name": "TRÀ ĐÁ", "qty": 2, "total_price": 6000}]
    assert cloud["ok"] is False and "not available" in cloud["error"]
    assert client.post("/compare", data={}).status_code == 400


def test_amount_reread_runs_for_local_model_only(monkeypatch: pytest.MonkeyPatch) -> None:
    reviewed: list[str] = []
    mismatch = ReceiptExtraction(
        currency="VND", items=[LineItem(name="TRÀ ĐÁ", qty=2, total_price=12000)],
        total=GroundedField(value="6,000"),
    )

    class Engine(_StubEngine):
        def extract(self, image):
            result = super().extract(image)
            result.extraction = mismatch.model_copy(deep=True)
            return result

    monkeypatch.setattr(mobile_server, "_get_engine", lambda choice="local": Engine())
    monkeypatch.setattr(mobile_server, "review_line_amounts",
                        lambda engine, image, receipt: reviewed.append("x") or receipt)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("MOBILE_CLOUD_REVIEW", raising=False)
    monkeypatch.setenv("API_KEY", "test-key")
    client = TestClient(mobile_server.create_app())
    files = {"image": ("r.png", _png_bytes(), "image/png")}

    client.post("/api/scan?model=cloud", files=files)
    assert reviewed == []
    client.post("/api/scan?model=local", files=files)
    assert reviewed == ["x"]


def test_static_files_and_examples_are_cacheable_at_the_edge(client: TestClient) -> None:
    for path in ("/", "/static/app.js", "/sw.js", "/api/samples"):
        assert "s-maxage=86400" in client.get(path).headers["cache-control"], path
    assert "no-store" in client.get("/api/status").headers.get("cache-control", "no-store") or \
        "s-maxage" not in client.get("/api/status").headers.get("cache-control", "")

    sample = client.get("/api/samples").json()["samples"][0]
    thumb = client.get(sample["thumb_url"])
    full = client.get(f"/api/samples/{sample['filename']}")
    assert thumb.headers["content-type"] == "image/jpeg" and "max-age=3600" in thumb.headers["cache-control"]
    assert len(thumb.content) < len(full.content) / 5
    assert Image.open(io.BytesIO(thumb.content)).width <= 160


def test_reply_skips_the_photo_the_phone_already_has(client: TestClient) -> None:
    files = {"image": ("r.png", _png_bytes(), "image/png")}
    with_photo = client.post("/api/scan", files=files).json()
    without = client.post("/api/scan", files=files, data={"client_image": "1"}).json()
    assert with_photo["original_image"].startswith("data:image/jpeg")
    assert without["original_image"] is None and without["grounded_image"]
