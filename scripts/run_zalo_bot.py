"""Run a Zalo receipt bot in a dedicated process using long polling."""

import os
import time

from src.config import get_default_config
from src.vlm_engine import VLMEngine
from src.zalo import ZaloError, ZaloReceiptBatch, call_zalo


def main() -> None:
    config = get_default_config()
    token = os.getenv("ZALO_BOT_TOKEN", "").strip()
    chat_id = os.getenv("ZALO_CHAT_ID", "").strip()
    backend = os.getenv("ZALO_INFERENCE_BACKEND", "api").strip().lower()
    if backend not in ("api", "local"):
        raise SystemExit("Set ZALO_INFERENCE_BACKEND to api or local.")
    if not (token and chat_id):
        raise SystemExit("Set ZALO_BOT_TOKEN and ZALO_CHAT_ID.")
    if backend == "api" and not config.api_key:
        raise SystemExit("Set API_KEY or select the local inference backend.")
    try:
        call_zalo(token, "getMe")
    except ZaloError as exc:
        raise SystemExit(str(exc)) from None
    bot = ZaloReceiptBatch(token, chat_id, VLMEngine(backend=backend, config=config))
    print("Listening for receipt photos in the configured Zalo chat.", flush=True)
    while True:
        try:
            event = call_zalo(token, "getUpdates", {"timeout": 30}).get("result")
            if event:
                bot.handle(event)
            else:
                time.sleep(1)
        except ZaloError as exc:
            print(exc, flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
