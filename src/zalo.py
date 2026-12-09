"""Zalo Bot Platform transport and receipt replies."""

from collections import defaultdict
from decimal import Decimal
from io import BytesIO
import re
from urllib.parse import urlsplit

import httpx
from PIL import Image, ImageOps

from src.bill_split import SPLIT_HELP, SplitError, interpret_split, parse_command, split_receipts
from src.schema import ReceiptExtraction
from src.verifier import parse_amount, verify_receipt
from src.vlm_engine import VLMEngine

API_BASE = "https://bot-api.zaloplatforms.com"
MAX_BATCH_PHOTOS = 10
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
        return ImageOps.exif_transpose(image).convert("RGB")


def private_message(event: dict, allowed_chat_id: str) -> dict:
    message = event.get("message") or {}
    sender = message.get("from") or {}
    chat = message.get("chat") or {}
    if sender.get("is_bot") or chat.get("chat_type") != "PRIVATE" or chat.get("id") != allowed_chat_id:
        return {}
    return message


def extract_photo(url: str, engine: VLMEngine) -> ReceiptExtraction | None:
    try:
        with download_photo(url) as photo:
            return engine.extract(photo).extraction
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, Image.DecompressionBombError):
        return None


def send_reply(token: str, chat_id: str, text: str) -> None:
    call_zalo(token, "sendMessage", {"chat_id": chat_id, "text": text})


def reply_to_photo(token: str, event: dict, engine: VLMEngine, allowed_chat_id: str) -> bool:
    message = private_message(event, allowed_chat_id)
    if not message or event.get("event_name") != "message.image.received":
        return False

    receipt = extract_photo(message.get("photo_url") or "", engine)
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

    send_reply(token, allowed_chat_id, reply)
    return True


def batch_summary(receipts: list[ReceiptExtraction | None]) -> str:
    lines = [f"Kết quả {len(receipts)} hóa đơn"]
    totals: dict[str, Decimal] = defaultdict(Decimal)
    excluded = 0
    for number, receipt in enumerate(receipts, start=1):
        if receipt is None:
            lines.append(f"{number}. Không đọc được ảnh")
            excluded += 1
            continue

        merchant = " ".join((receipt.merchant.value or "Không rõ cửa hàng").split())[:45]
        total = " ".join((receipt.total.value or "Không rõ tổng tiền").split())[:30]
        currency = (receipt.currency or "").strip().upper()
        has_currency = re.fullmatch(r"[A-Z]{3}", currency) is not None
        lines.append(f"{number}. {merchant} | {total} {currency if has_currency else ''}".rstrip())

        amount = parse_amount(receipt.total.value, currency_hint=currency)
        if amount is None or not has_currency:
            excluded += 1
            continue
        value = Decimal(str(amount))
        if not value.is_finite() or abs(value) >= Decimal("1e24"):
            excluded += 1
            continue
        totals[currency] += value

    if totals:
        lines.append("Cộng theo tiền tệ:")
        for currency, total in sorted(totals.items()):
            formatted = format(total, ",f")
            if "." in formatted:
                formatted = formatted.rstrip("0").rstrip(".")
            lines.append(f"{currency} {formatted}")
    if excluded:
        lines.append(f"Không tính vào tổng: {excluded} hóa đơn thiếu số tiền hoặc đơn vị tiền tệ hợp lệ.")
    return "\n".join(lines)


class ZaloReceiptBatch:
    def __init__(
        self, token: str, chat_id: str, engine: VLMEngine, split_engine: VLMEngine | None = None
    ) -> None:
        self.split_engine = split_engine or engine
        self.token = token
        self.chat_id = chat_id
        self.engine = engine
        self.photos: dict[str, str] | None = None
        self.receipts: list[ReceiptExtraction | None] | None = None

    def finish(self, command: str, natural_request: str | None = None) -> None:
        if self.receipts is None:
            if not self.photos:
                send_reply(self.token, self.chat_id, "Gõ /batch rồi gửi tối đa 10 ảnh hóa đơn.")
                return
            self.receipts = [extract_photo(url, self.engine) for url in self.photos.values()]
        self.photos = None
        if natural_request is not None:
            command, names = interpret_split(self.split_engine, self.receipts, natural_request)
            _, _, rules, _ = parse_command(command)
            details = []
            if names:
                details.append(", ".join(f"{i}. {name}" for i, name in enumerate(names, 1)))
            for item, people in rules:
                details.append(f"{item}: " + ", ".join(str(person + 1) for person in people))
            reply = "\n".join([*details, split_receipts(self.receipts, command)])
        else:
            reply = batch_summary(self.receipts) if command == "/done" else split_receipts(self.receipts, command)
        while len(reply) > 1900:
            boundary = reply.rfind("\n", 0, 1900)
            if boundary <= 0:
                boundary = 1900
            send_reply(self.token, self.chat_id, reply[:boundary])
            reply = reply[boundary:].lstrip("\n")
        send_reply(self.token, self.chat_id, reply)

    def handle(self, event: dict) -> None:
        message = private_message(event, self.chat_id)
        if not message:
            return

        event_name = event.get("event_name")
        text = (message.get("text") or "").strip()
        command = text.lower()
        if event_name == "message.text.received":
            if command in {"/batch", "start a batch", "start a new batch", "bắt đầu lô mới"}:
                if self.photos is None:
                    self.photos = {}
                    self.receipts = None
                    reply = "Gửi tối đa 10 ảnh, rồi nhắn cách bạn muốn chia tiền. Ví dụ: Chia cho 3 người, người thứ 3 không uống cà phê."
                else:
                    reply = "Đang có một lô ảnh. Gõ /split để xem cách chia hoặc /cancel để hủy."
            elif command == "/cancel":
                self.photos = None
                self.receipts = None
                reply = "Đã hủy lô ảnh."
            elif command in {"/split", "/help"}:
                reply = SPLIT_HELP
            elif command == "/done" or command.startswith("/split "):
                try:
                    if command != "/done":
                        parse_command(command)
                    self.finish(command)
                    return
                except SplitError as exc:
                    reply = str(exc)
            elif text and not command.startswith("/") and (self.photos or self.receipts is not None):
                try:
                    self.finish(command, natural_request=text)
                    return
                except SplitError as exc:
                    reply = str(exc)
            else:
                return
            send_reply(self.token, self.chat_id, reply)
        elif event_name == "message.image.received":
            if self.photos is None:
                reply_to_photo(self.token, event, self.engine, self.chat_id)
                return
            if len(self.photos) < MAX_BATCH_PHOTOS and self.receipts is None:
                url = message.get("photo_url") or ""
                self.photos.setdefault(message.get("message_id") or url, url)
                if len(self.photos) == MAX_BATCH_PHOTOS:
                    send_reply(self.token, self.chat_id, "Đã nhận 10 ảnh. Hãy nhắn cách bạn muốn chia tiền hoặc gõ /done để xem tổng.")
