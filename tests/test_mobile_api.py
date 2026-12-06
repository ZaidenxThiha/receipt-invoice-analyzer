"""Unit & integration tests for the customer-facing Mobile Web App (Starlette PWA)."""

from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image
from starlette.testclient import TestClient

from mobile_app import server as mobile_server
from src.schema import GroundedField, InferenceResult, LineItem, ReceiptExtraction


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
    monkeypatch.setattr(mobile_server, "_get_engine", lambda: _StubEngine())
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
