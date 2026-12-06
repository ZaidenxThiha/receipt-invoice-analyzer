"""Run a Zalo receipt bot in a dedicated process using long polling."""

import os
import time

from src.config import get_default_config
from src.vlm_engine import VLMEngine
from src.zalo import ZaloError, call_zalo, reply_to_photo


def main() -> None:
    config = get_default_config()
    token = os.getenv("ZALO_BOT_TOKEN", "").strip()
    chat_id = os.getenv("ZALO_CHAT_ID", "").strip()
    if not (token and chat_id and config.api_key):
        raise SystemExit("Set ZALO_BOT_TOKEN, ZALO_CHAT_ID, and API_KEY.")
    try:
        call_zalo(token, "getMe")
    except ZaloError as exc:
        raise SystemExit(str(exc)) from None
    engine = VLMEngine(backend="api", config=config)
    print("Listening for receipt photos in the configured Zalo chat.", flush=True)
    while True:
        try:
            event = call_zalo(token, "getUpdates", {"timeout": 30}).get("result")
            if event:
                reply_to_photo(token, event, engine, chat_id)
            else:
                time.sleep(1)
        except ZaloError as exc:
            print(exc, flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
