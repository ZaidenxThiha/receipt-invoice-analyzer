"""Run a Zalo receipt bot in a dedicated process using long polling."""

import os
import time
from dataclasses import replace

from src.config import get_default_config
from src.vlm_engine import VLMEngine
from src.zalo import ZaloError, ZaloReceiptBatch, call_zalo


def main() -> None:
    config = get_default_config()
    token = os.getenv("ZALO_BOT_TOKEN", "").strip()
    chat_id = os.getenv("ZALO_CHAT_ID", "").strip()
    backend = os.getenv("ZALO_INFERENCE_BACKEND", "api").strip().lower()
    split_backend = os.getenv("ZALO_SPLIT_BACKEND", "").strip().lower()
    gwai_key = os.getenv("GWAI_API_KEY", "").strip()
    if backend not in ("api", "local", "gwai"):
        raise SystemExit("Set ZALO_INFERENCE_BACKEND to api, local, or gwai.")
    if split_backend not in ("", "gwai"):
        raise SystemExit("Leave ZALO_SPLIT_BACKEND empty to reuse the receipt model, or set it to gwai.")
    if "gwai" in (backend, split_backend) and not gwai_key:
        raise SystemExit("Set GWAI_API_KEY to your gateway key.")
    if not (token and chat_id):
        raise SystemExit("Set ZALO_BOT_TOKEN and ZALO_CHAT_ID.")
    if backend == "api" and not config.api_key:
        raise SystemExit("Set API_KEY or select the local inference backend.")
    try:
        call_zalo(token, "getMe")
    except ZaloError as exc:
        raise SystemExit(str(exc)) from None
    receipt_config = replace(config, api_key=gwai_key) if backend == "gwai" else config
    engine = VLMEngine(backend=backend, config=receipt_config)
    split_engine = (
        VLMEngine(backend="gwai", config=replace(config, api_key=gwai_key))
        if split_backend == "gwai" and backend != "gwai" else engine
    )
    bot = ZaloReceiptBatch(token, chat_id, engine, split_engine)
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
