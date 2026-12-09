"""Configuration for the receipt model API, loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REAL_SAMPLES_DIR = DATA_DIR / "real_samples"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"

DEFAULT_API_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_API_MODEL_NAME = "qwen2.5-vl-7b-instruct"

# Seconds to wait for one model reply, kept just under Vercel's 180 s maxDuration.
DEFAULT_REQUEST_TIMEOUT = 170.0


@dataclass(slots=True)
class AppConfig:
    """Runtime settings for VLM inference and evaluation."""

    max_new_tokens: int = 1024
    temperature: float = 0.0
    api_base_url: str = DEFAULT_API_BASE_URL
    api_key: str = ""
    api_model_name: str = DEFAULT_API_MODEL_NAME
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    # Box coordinates the API model returns: "auto" picks 0-1000 for Qwen3-VL, pixels otherwise.
    api_coord_space: str = "auto"


def get_default_config() -> AppConfig:
    """Load default configuration from environment variables with safe fallbacks."""
    return AppConfig(
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "1024")),
        temperature=float(os.getenv("TEMPERATURE", "0.0")),
        api_base_url=os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL),
        api_key=os.getenv("API_KEY", ""),
        api_model_name=os.getenv("MODEL_NAME", DEFAULT_API_MODEL_NAME),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT", str(DEFAULT_REQUEST_TIMEOUT))),
        api_coord_space=os.getenv("API_COORD_SPACE", "auto").strip().lower() or "auto",
    )
