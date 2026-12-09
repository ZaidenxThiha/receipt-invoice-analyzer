"""Configuration, device detection, and dynamic resolution defaults for Qwen2.5-VL."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REAL_SAMPLES_DIR = DATA_DIR / "real_samples"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"

# Qwen2.5-VL Naive Dynamic Resolution limits (patch stride = 28x28)
DEFAULT_LOCAL_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_API_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_API_MODEL_NAME = "qwen2.5-vl-7b-instruct"
GWAI_MESSAGES_URL = "https://1gw.gwai.cloud/v1/messages"
GWAI_MODEL_NAME = "deepseek-v4.1-flash-1017"

# Seconds to wait for one model reply. A serverless GPU's first scan after idle
# includes a cold start, so this stays just under Vercel's 180 s maxDuration.
DEFAULT_REQUEST_TIMEOUT = 170.0

DEFAULT_MIN_PIXELS = 256 * 28 * 28   # 200,704 px
DEFAULT_MAX_PIXELS = 1024 * 28 * 28  # 802,816 px (safe for 16GB unified memory / T4 GPU)

# Resolution presets for UI / CLI convenience
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "Fast (512 tokens)": (256 * 28 * 28, 512 * 28 * 28),
    "Balanced (1024 tokens)": (256 * 28 * 28, 1024 * 28 * 28),
    "High Detail (1280 tokens)": (256 * 28 * 28, 1280 * 28 * 28),
}

DeviceType = Literal["mps", "cuda", "cpu"]


def detect_device() -> DeviceType:
    """Detect best available PyTorch compute device (mps > cuda > cpu)."""
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def detect_torch_dtype(device: DeviceType):
    """Select an appropriate floating-point dtype for the target device."""
    import torch

    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        # float16 is fast and broadly supported across Apple Silicon MPS kernels
        return torch.float16
    return torch.float32


def get_device_display_name(device: DeviceType | None = None) -> str:
    """Human-readable label for UI badges and logs."""
    dev = device or detect_device()
    if dev == "mps":
        return "MPS (Apple Silicon)"
    if dev == "cuda":
        try:
            import torch

            name = torch.cuda.get_device_name(0)
            return f"CUDA ({name})"
        except Exception:
            return "CUDA GPU"
    return "CPU"


@dataclass(slots=True)
class AppConfig:
    """Runtime settings for VLM inference and evaluation."""

    local_model_id: str = DEFAULT_LOCAL_MODEL_ID
    min_pixels: int = DEFAULT_MIN_PIXELS
    max_pixels: int = DEFAULT_MAX_PIXELS
    max_new_tokens: int = 1024
    temperature: float = 0.0
    api_base_url: str = DEFAULT_API_BASE_URL
    api_key: str = ""
    api_model_name: str = DEFAULT_API_MODEL_NAME
    device: DeviceType = "cpu"
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    # Box coordinates the API model returns: "auto" picks 0-1000 for Qwen3-VL, pixels otherwise.
    api_coord_space: str = "auto"


def get_default_config() -> AppConfig:
    """Load default configuration from environment variables with safe fallbacks."""
    return AppConfig(
        local_model_id=os.getenv("LOCAL_MODEL_ID", DEFAULT_LOCAL_MODEL_ID),
        min_pixels=int(os.getenv("MIN_PIXELS", str(DEFAULT_MIN_PIXELS))),
        max_pixels=int(os.getenv("MAX_PIXELS", str(DEFAULT_MAX_PIXELS))),
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "1024")),
        temperature=float(os.getenv("TEMPERATURE", "0.0")),
        api_base_url=os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL),
        api_key=os.getenv("API_KEY", ""),
        api_model_name=os.getenv("MODEL_NAME", DEFAULT_API_MODEL_NAME),
        device=detect_device(),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT", str(DEFAULT_REQUEST_TIMEOUT))),
        api_coord_space=os.getenv("API_COORD_SPACE", "auto").strip().lower() or "auto",
    )
