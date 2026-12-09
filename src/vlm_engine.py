"""Unified VLM inference engine supporting Local Qwen2.5-VL and OpenAI-compatible APIs."""

from __future__ import annotations

import base64
import gc
import io
import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Literal

import httpx
from PIL import Image

from src.config import (
    AppConfig,
    DEFAULT_REQUEST_TIMEOUT,
    GWAI_MESSAGES_URL,
    GWAI_MODEL_NAME,
    detect_device,
    detect_torch_dtype,
    get_default_config,
)
from src.image_io import API_MAX_PIXELS, resize_to_pixel_budget
from src.prompts import (
    EXAMPLE_ONLY_VALUES,
    EXTRACTION_SYSTEM_PROMPT,
    QA_SYSTEM_PROMPT,
    build_extraction_prompt,
    build_qa_prompt,
)
from src.schema import InferenceResult, ReceiptExtraction
from src.visualizer import scale_bbox


def extract_json_from_text(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from raw VLM output.

    Handles:
    - Direct clean JSON
    - Reasoning blocks (``<think>...</think>``)
    - Markdown code fences (````json ... ````)
    - Leading/trailing chatter around the JSON object
    - Minor trailing comma formatting errors
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("Model returned empty output.")

    text = raw_text.strip()
    # Strip optional thinking tags
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # 1. Try extracting from fenced markdown block first
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates: list[str] = []
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    # 2. Direct full string
    candidates.append(text)

    # 3. Balanced outermost brace extraction
    start = text.find("{")
    complete = False
    if start != -1:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start : i + 1])
                        complete = True
                        break

    # 4. Regex greedy fallback
    regex_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if regex_match:
        candidates.append(regex_match.group(0))

    # 5. Output cut off at the token limit (often a small model repeating one row):
    #    keep everything up to the last complete list or object, then close the rest.
    last_close = max(text.rfind("]"), text.rfind("}"))
    if start != -1 and not complete and last_close > start:
        candidates.append(_repair_brackets(text[start : last_close + 1]))

    # 6. Bracket repair for small models that forget to close a list before the next key
    if start != -1:
        candidates.append(_repair_brackets(text[start:]))

    last_error: Exception | None = None
    for candidate in candidates:
        for cleaned in (
            candidate,
            re.sub(r",\s*([}\]])", r"\1", candidate),  # remove trailing commas
        ):
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    if not complete and "items" in parsed:
                        parsed["items"] = _collapse_runaway_rows(parsed["items"])
                    return parsed
            except json.JSONDecodeError as exc:
                last_error = exc

    snippet = text[:240].replace("\n", " ")
    raise ValueError(f"Could not extract valid JSON object from response: {snippet!r}") from last_error


def _drop_example_values(extraction: ReceiptExtraction) -> ReceiptExtraction:
    """Blank fields the model copied word for word from the prompt's example receipt."""
    for name, copied in EXAMPLE_ONLY_VALUES.items():
        field = getattr(extraction, name)
        if field is not None and field.value is not None and field.value.strip() in copied:
            field.value = None
            field.bbox_2d = None
    return extraction


def _collapse_runaway_rows(items: Any, run: int = 3) -> Any:
    """In a cut-off answer, 3+ identical rows in a row are a generation loop: keep one.

    Two identical rows next to each other stay (receipts print repeated orders that way).
    """
    if not isinstance(items, list):
        return items
    kept: list[Any] = []
    index = 0
    while index < len(items):
        end = index
        while end + 1 < len(items) and items[end + 1] == items[index]:
            end += 1
        length = end - index + 1
        kept.extend(items[index : end + 1] if length < run else [items[index]])
        index = end + 1
    return kept


def _repair_brackets(text: str) -> str:
    """Rebalance [] and {} in almost-JSON, leaving string contents untouched.

    - A ``"key":`` met while a list is open closes the open lists first (the model
      wrote ``[..., ["Total", 667000]], "total": ...`` without ending ``items``).
    - A closer that does not match the innermost opener closes the lists in between,
      or is dropped if nothing matches; unclosed openers are closed at the end.
    """
    out: list[str] = []
    stack: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            token = text[i : j + 1]
            k = j + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] == ":" and stack and stack[-1] == "[" and "{" in stack:
                while out and out[-1].strip() in ("", ","):
                    out.pop()
                while stack and stack[-1] == "[":
                    out.append("]")
                    stack.pop()
                out.append(",")
            out.append(token)
            i = j + 1
            continue
        if ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            opener = "[" if ch == "]" else "{"
            if opener not in stack:
                i += 1
                continue
            while stack[-1] != opener:
                out.append("]" if stack.pop() == "[" else "}")
            stack.pop()
        out.append(ch)
        if not stack and ch in "]}":
            break
        i += 1
    out.extend("]" if c == "[" else "}" for c in reversed(stack))
    return "".join(out)


def encode_image_to_base64(
    image: Image.Image,
    max_pixels: int = API_MAX_PIXELS,
    jpeg_quality: int = 92,
) -> tuple[str, tuple[int, int]]:
    """Encode a PIL image as a base64 JPEG data URL and return (data_url, encoded_size).

    The image is fitted to a pixel budget on the 28 px patch grid, so tall receipts
    stay legible and a Qwen server receives a size it will not resize again; the
    returned size is then the frame the model's pixel bounding boxes refer to.
    """
    rgb = resize_to_pixel_budget(image.convert("RGB"), max_pixels=max_pixels)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=jpeg_quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}", rgb.size


def _rescale_extraction_bboxes(
    extraction: ReceiptExtraction,
    target_size: tuple[int, int],
    source_size: tuple[int, int] | None,
    coord_space: Literal["auto", "pixel", "normalized_1000"] = "auto",
) -> ReceiptExtraction:
    """Normalize all extracted bounding boxes into original image pixel coordinates."""
    for field in extraction.grounded_fields().values():
        if field.bbox_2d is not None:
            scaled = scale_bbox(
                field.bbox_2d,
                image_size=target_size,
                coord_space=coord_space,
                source_size=source_size,
            )
            field.bbox_2d = list(scaled) if scaled is not None else None

    for item in extraction.items:
        if item.bbox_2d is not None:
            scaled = scale_bbox(
                item.bbox_2d,
                image_size=target_size,
                coord_space=coord_space,
                source_size=source_size,
            )
            item.bbox_2d = list(scaled) if scaled is not None else None

    return extraction


class BaseVLMBackend(ABC):
    """Abstract interface for interchangeable VLM inference backends."""

    backend_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        image: Image.Image | None,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Run multimodal generation and return ``(raw_text, metadata)``."""


class LocalHFBackend(BaseVLMBackend):
    """Local Hugging Face inference backend for Qwen2.5-VL (MPS / CUDA / CPU)."""

    backend_name = "local"

    def __init__(
        self,
        model_id: str | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        device: Literal["mps", "cuda", "cpu"] | None = None,
        max_new_tokens: int = 1024,
    ) -> None:
        cfg = get_default_config()
        self.model_name = model_id or cfg.local_model_id
        self.min_pixels = min_pixels or cfg.min_pixels
        self.max_pixels = max_pixels or cfg.max_pixels
        self.device = device or detect_device()
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        """Lazily load Qwen2.5-VL model weights and processor onto the detected device."""
        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype = detect_torch_dtype(self.device)
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"

        try:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                **load_kwargs,
            )
        except TypeError:
            # Backward compatibility for transformers versions expecting torch_dtype
            load_kwargs.pop("dtype", None)
            load_kwargs["torch_dtype"] = dtype
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                **load_kwargs,
            )

        if self.device in ("mps", "cpu"):
            self._model = self._model.to(self.device)

        self._model.eval()
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                size={"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels},
            )
        except Exception:
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )

    def _compute_resized_dimensions(self, image: Image.Image) -> tuple[int, int]:
        """Compute exact (width, height) that Qwen2.5-VL's smart_resize uses internally."""
        try:
            from qwen_vl_utils import smart_resize

            orig_w, orig_h = image.size
            resized_h, resized_w = smart_resize(
                orig_h,
                orig_w,
                factor=28,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )
            return int(resized_w), int(resized_h)
        except Exception:
            return image.size

    def generate(
        self,
        image: Image.Image | None,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        import torch
        from qwen_vl_utils import process_vision_info

        self.load()

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if image is None:
            messages.append({"role": "user", "content": user_prompt})
        else:
            rgb_image = image.convert("RGB")
            resized_w, resized_h = self._compute_resized_dimensions(rgb_image)
            image_content = {
                "type": "image",
                "image": rgb_image,
                "min_pixels": self.min_pixels,
                "max_pixels": self.max_pixels,
            }
            first_prompt = history[0]["content"] if history else user_prompt
            messages.append({
                "role": "user",
                "content": [image_content, {"type": "text", "text": first_prompt}],
            })
            if history:
                for turn in history[1:]:
                    messages.append({"role": turn["role"], "content": turn["content"]})
                messages.append({"role": "user", "content": user_prompt})

        text_prompt = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
            )

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        decoded = self._processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        # Reclaim accelerator memory cleanly between runs
        del inputs, generated_ids, trimmed
        if self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        return decoded.strip(), {
            "source_size": (resized_w, resized_h) if image is not None else None,
            "coord_space": "pixel",
            "device": self.device,
        }


def resolve_api_coord_space(model_name: str, setting: str = "auto") -> str:
    """Box coordinate space of an API model.

    Qwen2.5-VL answers in pixels of the image it was sent; Qwen3-VL answers on a
    0-1000 grid whatever the image size. "auto" decides from the model name.
    """
    setting = (setting or "auto").strip().lower()
    if setting in ("pixel", "normalized_1000"):
        return setting
    if setting in ("1000", "norm1000", "normalized"):
        return "normalized_1000"
    return "normalized_1000" if re.search(r"qwen-?3", model_name.lower()) else "pixel"


def _is_qwen_cloud(base_url: str) -> bool:
    host = base_url.lower()
    return any(name in host for name in ("dashscope", "qwencloud", "aliyuncs"))


class OpenAICompatBackend(BaseVLMBackend):
    """OpenAI-compatible multimodal API backend (DashScope, vLLM, OpenRouter, Ollama, OpenAI)."""

    backend_name = "api"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        coord_space: str | None = None,
    ) -> None:
        cfg = get_default_config()
        self.base_url = (base_url or cfg.api_base_url).strip()
        self.api_key = (api_key if api_key is not None else cfg.api_key).strip()
        self.model_name = (model_name or cfg.api_model_name).strip()
        self.coord_space = resolve_api_coord_space(self.model_name, coord_space or cfg.api_coord_space)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self._client: Any = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.api_key and not any(
                local_host in self.base_url for local_host in ("localhost", "127.0.0.1", "0.0.0.0")
            ):
                raise ValueError(
                    "API Key is required for remote API Mode. Set API_KEY in .env or the sidebar."
                )
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key or "not-needed",
                timeout=self.timeout,
                # A retry after a long timeout would run past Vercel's 180 s limit.
                max_retries=0,
            )
        return self._client

    def generate(
        self,
        image: Image.Image | None,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        client = self._get_client()
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        encoded_size = None
        if image is None:
            messages.append({"role": "user", "content": user_prompt})
        else:
            data_url, encoded_size = encode_image_to_base64(image)
            first_prompt = history[0]["content"] if history else user_prompt
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": first_prompt},
                ],
            })
            if history:
                for turn in history[1:]:
                    messages.append({"role": turn["role"], "content": turn["content"]})
                messages.append({"role": "user", "content": user_prompt})

        request_kwargs: dict[str, Any] = {}
        if _is_qwen_cloud(self.base_url):
            # Qwen3 models on Alibaba Cloud can "think" before answering: slower and billed
            # as output tokens, with no gain for reading a receipt.
            request_kwargs["extra_body"] = {"enable_thinking": False}

        request_started = time.perf_counter()
        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_new_tokens or self.max_new_tokens,
            temperature=self.temperature,
            **request_kwargs,
        )
        content = response.choices[0].message.content or ""
        return content.strip(), {
            "source_size": encoded_size,
            "coord_space": self.coord_space,
            "request_ms": round((time.perf_counter() - request_started) * 1000, 2),
            "prompt_tokens": getattr(getattr(response, "usage", None), "prompt_tokens", None),
            "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", None),
        }


class GwaiMessagesBackend(BaseVLMBackend):
    """DeepSeek through GWAI's Anthropic-compatible Messages endpoint."""

    backend_name = "gwai"
    model_name = GWAI_MODEL_NAME

    def __init__(self, api_key: str, timeout: float = DEFAULT_REQUEST_TIMEOUT) -> None:
        self.api_key = api_key.strip()
        self.timeout = timeout

    def generate(
        self,
        image: Image.Image | None,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if not self.api_key:
            raise ValueError("Enter your GWAI API key to use DeepSeek.")

        messages: list[dict[str, Any]] = []
        image_size = None
        if image is not None:
            data_url, image_size = encode_image_to_base64(image)
            media_header, data = data_url.split(",", 1)
            media_type = media_header.removeprefix("data:").removesuffix(";base64")
            first_prompt = history[0]["content"] if history else user_prompt
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": data},
                    },
                    {"type": "text", "text": first_prompt},
                ],
            })
            if history:
                messages.extend(history[1:])
                messages.append({"role": "user", "content": user_prompt})
        else:
            messages.append({"role": "user", "content": user_prompt})

        try:
            response = httpx.post(
                GWAI_MESSAGES_URL,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model_name,
                    "max_tokens": max_new_tokens or 1024,
                    "system": system_prompt,
                    "messages": messages,
                },
                timeout=self.timeout,
                follow_redirects=False,
            )
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise RuntimeError("GWAI rejected the API key or model access.") from None
            if status == 429:
                raise RuntimeError("GWAI rate or quota limit reached.") from None
            raise RuntimeError(f"GWAI request failed (HTTP {status}).") from None
        except (httpx.RequestError, ValueError):
            raise RuntimeError("Could not read a response from GWAI.") from None

        blocks = body.get("content") if isinstance(body, dict) else None
        if not isinstance(blocks, list):
            raise RuntimeError("GWAI returned an unexpected response.")
        text = "\n".join(
            block["text"] for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ).strip()
        if not text:
            raise RuntimeError("GWAI returned no text.")
        return text, {"source_size": image_size, "coord_space": "auto"}


class VLMEngine:
    """High-level facade wrapping interchangeable local and API VLM backends."""

    def __init__(
        self,
        backend: Literal["local", "api", "gwai"] = "local",
        config: AppConfig | None = None,
        custom_backend: BaseVLMBackend | None = None,
    ) -> None:
        self.config = config or get_default_config()
        self.backend_type = backend
        if custom_backend is not None:
            self.backend = custom_backend
        elif backend == "local":
            self.backend = LocalHFBackend(
                model_id=self.config.local_model_id,
                min_pixels=self.config.min_pixels,
                max_pixels=self.config.max_pixels,
                device=self.config.device,
                max_new_tokens=self.config.max_new_tokens,
            )
        elif backend == "api":
            self.backend = OpenAICompatBackend(
                base_url=self.config.api_base_url,
                api_key=self.config.api_key,
                model_name=self.config.api_model_name,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                timeout=self.config.request_timeout,
                coord_space=self.config.api_coord_space,
            )
        elif backend == "gwai":
            self.backend = GwaiMessagesBackend(self.config.api_key, timeout=self.config.request_timeout)
        else:
            raise ValueError(f"Unsupported backend: {backend!r}. Use 'local', 'api', or 'gwai'.")

    @property
    def model_name(self) -> str:
        return self.backend.model_name

    def warmup(self) -> float:
        """Pre-load local model weights so inference latency excludes one-time loading."""
        t0 = time.perf_counter()
        if isinstance(self.backend, LocalHFBackend):
            self.backend.load()
        return round(time.perf_counter() - t0, 3)

    def extract(self, image: Image.Image) -> InferenceResult:
        """Run structured receipt extraction + visual grounding with latency tracking."""
        orig_w, orig_h = image.size
        if self.backend.backend_name == "local":
            coord_hint = " Use absolute pixel coordinates relative to the input image."
        elif getattr(self.backend, "coord_space", "pixel") == "normalized_1000":
            coord_hint = " Use coordinates on a 0-1000 scale relative to the image width and height."
        else:
            coord_hint = " Use pixel coordinates [x1, y1, x2, y2] relative to the image."
        prompt = build_extraction_prompt(coord_hint=coord_hint)

        # Ensure one-time model loading happens before timing pure inference latency
        if isinstance(self.backend, LocalHFBackend):
            self.backend.load()

        t0 = time.perf_counter()
        try:
            raw_text, meta = self.backend.generate(
                image=image,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
                user_prompt=prompt,
                max_new_tokens=self.config.max_new_tokens,
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            return InferenceResult(
                extraction=None,
                raw_text="",
                elapsed_sec=elapsed,
                backend=self.backend.backend_name,
                model_name=self.backend.model_name,
                json_valid=False,
                error=str(exc),
                image_size=(orig_w, orig_h),
            )

        parse_started = time.perf_counter()
        elapsed = round(parse_started - t0, 3)
        metrics = {
            name: meta[name]
            for name in ("request_ms", "prompt_tokens", "completion_tokens")
            if type(meta.get(name)) in (int, float)
        }
        if source_size := meta.get("source_size"):
            metrics["input_width"], metrics["input_height"] = source_size

        try:
            parsed_dict = extract_json_from_text(raw_text)
            extraction = _drop_example_values(ReceiptExtraction.model_validate(parsed_dict))
            extraction = _rescale_extraction_bboxes(
                extraction=extraction,
                target_size=(orig_w, orig_h),
                source_size=meta.get("source_size"),
                coord_space=meta.get("coord_space", "auto"),
            )
            metrics["parse_ms"] = round((time.perf_counter() - parse_started) * 1000, 2)
            return InferenceResult(
                extraction=extraction,
                raw_text=raw_text,
                elapsed_sec=elapsed,
                backend=self.backend.backend_name,
                model_name=self.backend.model_name,
                json_valid=True,
                error=None,
                coord_space="pixel",
                image_size=(orig_w, orig_h),
                metrics=metrics,
            )
        except Exception as exc:
            metrics["parse_ms"] = round((time.perf_counter() - parse_started) * 1000, 2)
            return InferenceResult(
                extraction=None,
                raw_text=raw_text,
                elapsed_sec=elapsed,
                backend=self.backend.backend_name,
                model_name=self.backend.model_name,
                json_valid=False,
                error=f"JSON parsing/validation failed: {exc}",
                image_size=(orig_w, orig_h),
                metrics=metrics,
            )

    def interpret_text(self, system_prompt: str, text: str) -> dict[str, Any]:
        """Generate a structured response using the configured model without a photo."""
        raw_text, _ = self.backend.generate(
            image=None,
            system_prompt=system_prompt,
            user_prompt=text,
            max_new_tokens=512,
        )
        return extract_json_from_text(raw_text)

    def ask(
        self,
        image: Image.Image,
        extraction: ReceiptExtraction | dict[str, Any] | None,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, float]:
        """Answer an interactive follow-up question grounded on the image and extracted JSON."""
        extraction_dict = (
            extraction.model_dump() if isinstance(extraction, ReceiptExtraction) else extraction
        )
        prompt = build_qa_prompt(extraction_dict, question)
        if isinstance(self.backend, LocalHFBackend):
            self.backend.load()
        t0 = time.perf_counter()
        answer, _meta = self.backend.generate(
            image=image,
            system_prompt=QA_SYSTEM_PROMPT,
            user_prompt=prompt,
            history=history,
            max_new_tokens=512,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        return answer, elapsed
