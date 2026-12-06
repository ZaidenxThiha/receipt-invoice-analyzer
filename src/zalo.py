"""Zalo Bot Platform transport and receipt replies."""

from io import BytesIO
import re
from urllib.parse import urlsplit

import httpx
from PIL import Image

from src.verifier import verify_receipt
from src.vlm_engine import VLMEngine

API_BASE = "https://bot-api.zaloplatforms.com"
MAX_PHOTO_BYTES = 10 * 1024 * 1024
PHOTO_DOMAINS = ("zadn.vn", "zalo.me", "zaloplatforms.com", "zaloapp.com")


class ZaloError(RuntimeError):
    """A safe error for the configuration UI."""


def call_zalo(token: str, method: str, payload: dict | None = None) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9:_-]+", token):
        raise ZaloError("Enter a valid Zalo bot token.")
    try:
        response = httpx.post(f"{API_BASE}/bot{token}/{method}", json=payload or {}, timeout=40)
        response.raise_for_status()
        body = response.json()
    except (httpx.HTTPError, ValueError):
        raise ZaloError("Zalo could not complete the request. Check the token and try again.") from None
    if not isinstance(body, dict) or body.get("ok") is not True:
        raise ZaloError("Zalo rejected the request. Check the token and existing webhook settings.")
    return body


def download_photo(url: str) -> Image.Image:
    target = urlsplit(url)
    host = target.hostname or ""
    if (
        target.scheme != "https"
        or target.username is not None
        or target.port not in (None, 443)
        or not any(host == domain or host.endswith("." + domain) for domain in PHOTO_DOMAINS)
    ):
        raise ZaloError("The photo is outside the supported Zalo media domains.")
    contents = bytearray()
    with httpx.stream("GET", url, timeout=15, follow_redirects=False) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            contents.extend(chunk)
            if len(contents) > MAX_PHOTO_BYTES:
                raise ZaloError("The photo is too large.")
    with Image.open(BytesIO(contents)) as image:
        if image.width * image.height > 25_000_000:
            raise ZaloError("The photo resolution is too high.")
        return image.convert("RGB")


def reply_to_photo(token: str, event: dict, engine: VLMEngine, allowed_chat_id: str) -> bool:
    message = event.get("message") or {}
    sender = message.get("from") or {}
    chat = message.get("chat") or {}
    if (
        event.get("event_name") != "message.image.received"
        or sender.get("is_bot")
        or chat.get("chat_type") != "PRIVATE"
        or chat.get("id") != allowed_chat_id
    ):
        return False

    try:
        photo = download_photo(message.get("photo_url") or "")
        receipt = engine.extract(photo).extraction
    except (ZaloError, httpx.HTTPError, OSError, ValueError, Image.DecompressionBombError):
        receipt = None

    if receipt is None:
        reply = "Không thể đọc hóa đơn. Hãy thử ảnh rõ hơn hoặc kiểm tra cấu hình API."
    else:
        verification = verify_receipt(receipt)
        status = {
            "MATCH": "Khớp",
            "MISMATCH": "Không khớp",
            "INSUFFICIENT_DATA": "Không đủ dữ liệu",
        }[verification.status]
        reply = "\n".join([
            f"Cửa hàng: {(receipt.merchant.value or 'Không rõ')[:300]}",
            f"Ngày: {(receipt.date.value or 'Không rõ')[:100]}",
            f"Tổng tiền: {(receipt.total.value or 'Không rõ')[:100]} {(receipt.currency or '')[:20]}".rstrip(),
            f"Số dòng hàng: {len(receipt.items)}",
            f"Kiểm tra tổng: {status}",
        ])

    call_zalo(token, "sendMessage", {"chat_id": allowed_chat_id, "text": reply})
    return True
