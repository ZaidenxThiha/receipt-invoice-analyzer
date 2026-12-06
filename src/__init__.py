"""Multi-Lingual Receipt & Invoice Analyzer powered by Qwen2.5-VL."""

from src.config import AppConfig, detect_device, get_default_config
from src.schema import (
    GroundedField,
    InferenceResult,
    LineItem,
    ReceiptExtraction,
    VerificationResult,
)
from src.verifier import parse_amount, verify_receipt
from src.visualizer import draw_grounded_boxes
from src.vlm_engine import (
    LocalHFBackend,
    OpenAICompatBackend,
    VLMEngine,
    extract_json_from_text,
)

__all__ = [
    "AppConfig",
    "GroundedField",
    "InferenceResult",
    "LineItem",
    "LocalHFBackend",
    "OpenAICompatBackend",
    "ReceiptExtraction",
    "VLMEngine",
    "VerificationResult",
    "detect_device",
    "draw_grounded_boxes",
    "extract_json_from_text",
    "get_default_config",
    "parse_amount",
    "verify_receipt",
]
