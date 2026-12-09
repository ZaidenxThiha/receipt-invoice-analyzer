"""Minimalist Streamlit UI for the Multi-Lingual Receipt & Invoice Analyzer (Qwen2.5-VL)."""

from __future__ import annotations

import hashlib
import io
import json
from html import escape
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_NAME,
    EVAL_RESULTS_DIR,
    GWAI_MESSAGES_URL,
    GWAI_MODEL_NAME,
    REAL_SAMPLES_DIR,
    RESOLUTION_PRESETS,
    AppConfig,
    detect_device,
    get_default_config,
    get_device_display_name,
)
from src.image_io import open_oriented_image
from src.prompts import STARTER_QA_QUESTIONS
from src.schema import InferenceResult, ReceiptExtraction, VerificationResult
from src.verifier import verify_receipt
from src.visualizer import count_grounded_fields, draw_grounded_boxes, get_field_legend
from src.vlm_engine import VLMEngine
from src.zalo import ZaloError, call_zalo, reply_to_photo

# ---------------------------------------------------------------------------
# Page Configuration & Minimalist White Theme CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Receipt & Invoice Analyzer · Qwen2.5-VL",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Clean minimalist typography & white canvas */
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .block-container {
        padding-top: 4.1rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(8px);
    }
    /* Header bar */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.9rem;
        margin-bottom: 1.25rem;
        flex-wrap: wrap;
        gap: 0.65rem;
    }
    .app-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #0F172A;
        margin: 0;
    }
    .app-subtitle {
        font-size: 0.88rem;
        color: #64748B;
        margin: 0.15rem 0 0 0;
    }
    /* Pill badges */
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.6rem 0 0.85rem 0;
        align-items: center;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #E2E8F0;
        background: #F8FAFC;
        color: #334155;
    }
    .pill-blue {
        background: #EFF6FF;
        border-color: #BFDBFE;
        color: #1D4ED8;
    }
    .pill-green {
        background: #ECFDF5;
        border-color: #A7F3D0;
        color: #047857;
    }
    .pill-red {
        background: #FFF1F2;
        border-color: #FECDD3;
        color: #BE123C;
    }
    .pill-amber {
        background: #FFFBEB;
        border-color: #FDE68A;
        color: #B45309;
    }
    /* Metric cards */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        transition: border-color 0.15s ease;
    }
    .metric-card:hover {
        border-color: #CBD5E1;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        word-break: break-word;
    }
    .metric-sub {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    /* Legend dots */
    .legend-dot {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        display: inline-block;
    }
    /* Empty state card */
    .empty-card {
        border: 1px dashed #CBD5E1;
        border-radius: 12px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        background: #F8FAFC;
        color: #475569;
    }
    /* Verification banner */
    .verify-box {
        border-radius: 10px;
        padding: 0.8rem 1rem;
        font-size: 0.86rem;
        margin-bottom: 1rem;
        border: 1px solid;
    }
    .verify-match {
        background: #ECFDF5;
        border-color: #A7F3D0;
        color: #065F46;
    }
    .verify-mismatch {
        background: #FFF1F2;
        border-color: #FECDD3;
        color: #9F1239;
    }
    .verify-insufficient {
        background: #FFFBEB;
        border-color: #FDE68A;
        color: #92400E;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Engine Loader & Helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading local Qwen2.5-VL model (first run downloads weights)...")
def get_local_engine(model_id: str, min_pixels: int, max_pixels: int) -> VLMEngine:
    cfg = get_default_config()
    cfg.local_model_id = model_id
    cfg.min_pixels = min_pixels
    cfg.max_pixels = max_pixels
    engine = VLMEngine(backend="local", config=cfg)
    engine.backend.load()  # type: ignore[attr-defined]
    return engine


def build_engine(
    backend_mode: str,
    api_base_url: str,
    api_key: str,
    api_model: str,
    local_model_id: str,
    min_pixels: int,
    max_pixels: int,
) -> VLMEngine:
    if backend_mode == "Local Qwen2.5-VL-3B":
        return get_local_engine(local_model_id, min_pixels, max_pixels)
    cfg = get_default_config()
    cfg.api_base_url = api_base_url
    cfg.api_key = api_key
    cfg.api_model_name = api_model
    return VLMEngine(backend="gwai" if api_base_url == GWAI_MESSAGES_URL else "api", config=cfg)


def list_sample_images() -> list[Path]:
    if not REAL_SAMPLES_DIR.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted([p for p in REAL_SAMPLES_DIR.iterdir() if p.suffix.lower() in exts])


def format_sample_label(path: Path) -> str:
    stem = path.stem.replace("_", " ").strip()
    return stem.title()


def compute_image_hash(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_image_hash": None,
        "inference_result": None,
        "verification_result": None,
        "grounded_image": None,
        "chat_history": [],
        "pending_qa_question": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_analysis_state(new_hash: str) -> None:
    st.session_state["active_image_hash"] = new_hash
    st.session_state["inference_result"] = None
    st.session_state["verification_result"] = None
    st.session_state["grounded_image"] = None
    st.session_state["chat_history"] = []
    st.session_state["pending_qa_question"] = None


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

init_session_state()
default_cfg = get_default_config()
device_name = get_device_display_name(detect_device())
local_inference_available = all(
    find_spec(package) for package in ("torch", "transformers", "qwen_vl_utils")
)

with st.sidebar:
    st.markdown("### Configuration")

    backend_mode = st.radio(
        "Inference Backend",
        options=["Local Qwen2.5-VL-3B", "API Mode"] if local_inference_available else ["API Mode"],
        index=0,
        help="Switch between local Hugging Face inference and any OpenAI-compatible VLM gateway.",
    )

    st.markdown("---")

    if backend_mode == "API Mode":
        provider = st.selectbox("API provider", ["DashScope / OpenAI-compatible", "GWAI DeepSeek"])
        if provider == "GWAI DeepSeek":
            api_base_url = GWAI_MESSAGES_URL
            api_model = GWAI_MODEL_NAME
            key_help = "Enter the API key issued by your GWAI provider."
            st.caption(f"Model: {api_model}")
        elif local_inference_available:
            api_base_url = st.text_input("API Base URL", value=default_cfg.api_base_url)
            api_model = st.text_input("Model Name", value=default_cfg.api_model_name)
            key_help = "Loaded from .env if set. Leave blank for local vLLM/Ollama servers."
        else:
            api_base_url = DEFAULT_API_BASE_URL
            api_model = DEFAULT_API_MODEL_NAME
            key_help = "Enter your DashScope API key."
            st.caption(f"Hosted inference uses DashScope ({api_model}).")
        api_key = st.text_input(
            "API Key",
            value=default_cfg.api_key if local_inference_available and provider != "GWAI DeepSeek" else "",
            key=f"api_key_{provider}",
            type="password",
            help=key_help,
        )
        local_model_id = default_cfg.local_model_id
        min_pixels = default_cfg.min_pixels
        max_pixels = default_cfg.max_pixels
    else:
        api_base_url = default_cfg.api_base_url
        api_key = default_cfg.api_key
        api_model = default_cfg.api_model_name

        local_model_id = st.text_input(
            "Hugging Face Model ID",
            value=default_cfg.local_model_id,
        )
        preset_name = st.select_slider(
            "Dynamic Resolution Budget",
            options=list(RESOLUTION_PRESETS.keys()),
            value="Balanced (1024 tokens)",
            help="Controls Qwen2.5-VL Naive Dynamic Resolution (min_pixels / max_pixels).",
        )
        min_pixels, max_pixels = RESOLUTION_PRESETS[preset_name]
        st.caption(f"Device: **{device_name}** · max_pixels: `{max_pixels:,}`")

    st.markdown("---")
    with st.expander("Zalo bot configuration"):
        st.link_button("Open Zalo Bot Platform", "https://bot.zaloplatforms.com/")
        st.markdown("[How to create a bot and get its token](https://docs.zaloplatforms.com/docs/BOT/create_bot)")
        st.caption("In Zalo, open Bot Manager and create your bot. Zalo sends its token in a message.")
        zalo_token = st.text_input("Zalo bot token", type="password")
        if st.button("Check bot token"):
            try:
                call_zalo(zalo_token.strip(), "getMe")
                st.success("Zalo bot token verified.")
            except ZaloError as exc:
                st.error(str(exc))

        st.caption("Open a private chat with your new bot and send it a text message before looking up the chat ID.")
        if st.button("Find my private Zalo chat ID"):
            try:
                event = call_zalo(zalo_token.strip(), "getUpdates", {"timeout": 5}).get("result") or {}
                chat = (event.get("message") or {}).get("chat") or {}
                if chat.get("chat_type") == "PRIVATE" and chat.get("id"):
                    st.session_state["zalo_chat_id"] = str(chat["id"])
                    st.success("Private chat ID found.")
                else:
                    st.info("Send a text message to the bot in a private chat and try again.")
            except ZaloError as exc:
                st.error(str(exc))

        zalo_chat_id = st.text_input("Private Zalo chat ID", key="zalo_chat_id")
        st.caption("A test sends one photo to your configured inference API.")
        st.caption("With the bot worker running, send /batch in Zalo, then up to 10 photos. Describe how to split the bill in English or Vietnamese, or send /done for totals.")
        if st.button("Test receipt reply"):
            if backend_mode != "API Mode" or not api_key.strip() or not zalo_chat_id.strip():
                st.error("Select API Mode and enter an API key and private Zalo chat ID.")
            else:
                try:
                    token = zalo_token.strip()
                    event = call_zalo(token, "getUpdates", {"timeout": 5}).get("result") or {}
                    engine = build_engine(
                        backend_mode, api_base_url, api_key, api_model, local_model_id, min_pixels, max_pixels
                    )
                    if reply_to_photo(token, event, engine, zalo_chat_id.strip()):
                        st.success("Reply sent to the configured Zalo chat.")
                    else:
                        st.info("Send a receipt photo in the configured private chat and try again.")
                except ZaloError as exc:
                    st.error(str(exc))

    st.markdown("---")
    st.markdown("### Quick-Load Samples")
    sample_files = list_sample_images()
    sample_options = ["None (Use Uploaded File)"] + [format_sample_label(p) for p in sample_files]
    selected_sample_label = st.selectbox(
        "Choose a sample receipt",
        options=sample_options,
        index=1 if sample_files else 0,
        label_visibility="collapsed",
    )

    show_box_values = st.checkbox(
        "Show extracted values on bounding boxes",
        value=True,
    )

    st.markdown("---")
    st.caption(
        "Supports **English**, **Vietnamese**, **Indonesian**, and multi-lingual receipts "
        "with visual grounding & arithmetic verification."
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="app-header">
        <div>
            <p class="app-title">Multi-Lingual Receipt & Invoice Analyzer</p>
            <p class="app-subtitle">Qwen2.5-VL · Structured Extraction · Visual Grounding · Arithmetic Verification · Document Q&A</p>
        </div>
        <span class="pill pill-blue">{backend_mode} · {device_name if backend_mode.startswith("Local") else escape(api_model)}</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Resolve Active Image (Upload takes priority when provided)
# ---------------------------------------------------------------------------

left_col, right_col = st.columns([1.02, 1.28], gap="large")

active_image: Image.Image | None = None
active_source_name: str = ""

with left_col:
    uploaded_file = st.file_uploader(
        "Upload a receipt or invoice image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        active_image = open_oriented_image(uploaded_file)
        active_source_name = uploaded_file.name
    elif selected_sample_label != "None (Use Uploaded File)" and sample_files:
        idx = sample_options.index(selected_sample_label) - 1
        sample_path = sample_files[idx]
        active_image = open_oriented_image(sample_path)
        active_source_name = sample_path.name

    if active_image is not None:
        img_hash = compute_image_hash(active_image)
        if st.session_state["active_image_hash"] != img_hash:
            reset_analysis_state(img_hash)

        # Action button + View toggle
        btn_col, toggle_col = st.columns([0.85, 1.15], gap="small")
        with btn_col:
            analyze_clicked = st.button(
                "Analyze Receipt",
                type="primary",
                width="stretch",
            )
        with toggle_col:
            has_grounded = st.session_state["grounded_image"] is not None
            view_mode = st.segmented_control(
                "Image View",
                options=["Original", "Grounded"],
                default="Grounded" if has_grounded else "Original",
                label_visibility="collapsed",
                width="stretch",
            ) or ("Grounded" if has_grounded else "Original")

        if analyze_clicked:
            with st.spinner(f"Running {backend_mode} extraction & visual grounding..."):
                try:
                    engine = build_engine(
                        backend_mode=backend_mode,
                        api_base_url=api_base_url,
                        api_key=api_key,
                        api_model=api_model,
                        local_model_id=local_model_id,
                        min_pixels=min_pixels,
                        max_pixels=max_pixels,
                    )
                    res: InferenceResult = engine.extract(active_image)
                    st.session_state["inference_result"] = res
                    if res.extraction is not None:
                        st.session_state["verification_result"] = verify_receipt(res.extraction)
                        st.session_state["grounded_image"] = draw_grounded_boxes(
                            active_image,
                            res.extraction,
                            coord_space="pixel",
                            show_values=show_box_values,
                        )
                    else:
                        st.session_state["verification_result"] = None
                        st.session_state["grounded_image"] = None
                    st.session_state["chat_history"] = []
                    st.rerun()
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

        # Status pills under controls
        result: InferenceResult | None = st.session_state["inference_result"]
        if result is not None:
            ext = result.extraction
            lang_badge = (ext.language.upper() if ext else "—")
            n_boxes = count_grounded_fields(ext)
            st.markdown(
                f"""
                <div class="pill-row">
                    <span class="pill pill-blue">Latency: {result.elapsed_sec:.2f}s</span>
                    <span class="pill">Lang: {lang_badge}</span>
                    <span class="pill">Grounded: {n_boxes} fields</span>
                    <span class="pill">{active_image.size[0]}×{active_image.size[1]}px</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption(f"Loaded **{active_source_name}** ({active_image.size[0]}×{active_image.size[1]}px). Click **Analyze Receipt** to run Qwen2.5-VL.")

        # Render Original or Grounded Image
        display_img = active_image
        if view_mode == "Grounded" and result is not None and result.extraction is not None:
            display_img = draw_grounded_boxes(
                active_image,
                result.extraction,
                coord_space="pixel",
                show_values=show_box_values,
            )
            legend = get_field_legend(result.extraction)
            if legend:
                legend_html = "".join(
                    f'<span class="pill"><span class="legend-dot" style="background:{item["color"]};"></span>{item["label"]}</span>'
                    for item in legend
                )
                st.markdown(f'<div class="pill-row">{legend_html}</div>', unsafe_allow_html=True)

        st.image(display_img, width="stretch")
    else:
        st.markdown(
            """
            <div class="empty-card">
                <p style="font-size:1.05rem;font-weight:600;color:#0F172A;margin-bottom:0.4rem;">
                    Drop a receipt or invoice image to begin
                </p>
                <p style="font-size:0.86rem;margin:0;">
                    Upload a JPG, PNG, or WEBP image above, or pick a sample receipt from the sidebar.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Right Column Tabs
# ---------------------------------------------------------------------------

with right_col:
    tab_structured, tab_json, tab_qa, tab_bench = st.tabs(
        ["Structured Data", "Raw JSON", "Document Q&A", "CORD-v2 Benchmark"]
    )

    result = st.session_state["inference_result"]
    verif: VerificationResult | None = st.session_state["verification_result"]
    ext: ReceiptExtraction | None = result.extraction if result else None

    # ---- TAB 1: Structured Data ----
    with tab_structured:
        if result is None:
            st.markdown(
                """
                <div class="empty-card">
                    <p style="font-size:0.98rem;font-weight:600;color:#0F172A;margin-bottom:0.35rem;">
                        No extraction results yet
                    </p>
                    <p style="font-size:0.85rem;margin:0;">
                        Click <strong>Analyze Receipt</strong> on the left to extract line items, ground bounding boxes, and verify receipt arithmetic.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not result.json_valid or ext is None:
            st.error(f"Structured extraction failed: {result.error or 'Invalid JSON response.'}")
            if result.raw_text:
                with st.expander("View raw model output"):
                    st.code(result.raw_text, language="text")
        else:
            # Arithmetic Check badge styling
            if verif and verif.status == "MATCH":
                badge_html = '<span class="pill pill-green">✓ Verified</span>'
                verify_cls = "verify-box verify-match"
                delta_str = f"Δ = {verif.delta:+.2f}" if verif.delta is not None else "Verified"
            elif verif and verif.status == "MISMATCH":
                badge_html = '<span class="pill pill-red">✕ Mismatch</span>'
                verify_cls = "verify-box verify-mismatch"
                delta_str = f"Δ = {verif.delta:+.2f}" if verif.delta is not None else "Discrepancy"
            else:
                badge_html = '<span class="pill pill-amber">● Insufficient Data</span>'
                verify_cls = "verify-box verify-insufficient"
                delta_str = "Partial fields"

            merchant_val = ext.merchant.value or "Not detected"
            date_val = ext.date.value or "Not detected"
            total_val = ext.total.value or "Not detected"
            currency_sub = f"Currency: {ext.currency}" if ext.currency else f"Language: {ext.language.upper()}"

            st.markdown(
                f"""
                <div class="metric-grid">
                    <div class="metric-card">
                        <div class="metric-label">Merchant</div>
                        <div class="metric-value">{merchant_val}</div>
                        <div class="metric-sub">{ext.payment_method or "Receipt / Invoice"}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Date</div>
                        <div class="metric-value">{date_val}</div>
                        <div class="metric-sub">Language: {ext.language.upper()}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Total</div>
                        <div class="metric-value">{total_val}</div>
                        <div class="metric-sub">{currency_sub}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Arithmetic Check</div>
                        <div class="metric-value" style="margin-top:0.15rem;">{badge_html}</div>
                        <div class="metric-sub">{delta_str}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Secondary financial summary strip
            s_cols = st.columns(3)
            s_cols[0].metric("Subtotal", ext.subtotal.value or "—")
            s_cols[1].metric("Tax / VAT", ext.tax.value or "—")
            discount_display = ext.discount.value if ext.discount and ext.discount.value else "—"
            s_cols[2].metric("Discount", discount_display)

            if verif:
                st.markdown(
                    f'<div class="{verify_cls}"><strong>Arithmetic Audit:</strong> {verif.explanation}</div>',
                    unsafe_allow_html=True,
                )
                if verif.checks or verif.item_warnings:
                    with st.expander("Arithmetic verification details", expanded=(verif.status == "MISMATCH")):
                        for chk in verif.checks:
                            icon = "✅" if chk.passed else "❌"
                            st.markdown(f"- {icon} **{chk.name}**: `{chk.formula}` (Δ = `{chk.delta:+.2f}`)")
                        for warn in verif.item_warnings:
                            st.warning(warn)

            # Line Items Table
            st.markdown("#### Line Items")
            records = ext.to_items_records()
            if records:
                items_df = pd.DataFrame(records)
                st.dataframe(
                    items_df.sort_values("Category", kind="stable"), width="stretch", hide_index=True,
                    column_order=["Category", "Item", "Qty", "Unit Price", "Total Price"],
                )
            else:
                st.info("No individual line items were detected on this receipt.")
                items_df = pd.DataFrame(columns=["Item", "Qty", "Unit Price", "Total Price", "Category"])

            # Export Buttons
            json_bytes = json.dumps(ext.model_dump(), indent=2, ensure_ascii=False).encode("utf-8")
            csv_bytes = items_df.to_csv(index=False).encode("utf-8")
            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    label="Download JSON",
                    data=json_bytes,
                    file_name=f"{Path(active_source_name or 'receipt').stem}_extracted.json",
                    mime="application/json",
                    width="stretch",
                )
            with dl_c2:
                st.download_button(
                    label="Download CSV",
                    data=csv_bytes,
                    file_name=f"{Path(active_source_name or 'receipt').stem}_items.csv",
                    mime="text/csv",
                    width="stretch",
                )

    # ---- TAB 2: Raw JSON ----
    with tab_json:
        if result is None:
            st.info("Run **Analyze Receipt** to inspect the structured JSON and bounding-box coordinates.")
        else:
            if ext is not None:
                st.markdown("#### Validated Pydantic JSON Output")
                st.json(ext.model_dump())

                # Grounded Bounding Boxes summary table
                bbox_rows = [
                    {
                        "Field": name.title(),
                        "Value": fld.value or "—",
                        "bbox_2d [x1, y1, x2, y2]": str(fld.bbox_2d) if fld.bbox_2d else "—",
                    }
                    for name, fld in ext.grounded_fields().items()
                ]
                st.markdown("#### Visual Grounding Coordinates")
                st.dataframe(pd.DataFrame(bbox_rows), width="stretch", hide_index=True)

            with st.expander("Raw Model Response Text", expanded=(ext is None)):
                st.code(result.raw_text or "(empty)", language="json")

    # ---- TAB 3: Document Q&A ----
    with tab_qa:
        if active_image is None:
            st.info("Upload or select a receipt image first to ask questions.")
        else:
            st.markdown("#### Quick Starter Questions")
            q_cols = st.columns(3)
            for idx, q_text in enumerate(STARTER_QA_QUESTIONS):
                if q_cols[idx].button(q_text, key=f"starter_q_{idx}", width="stretch"):
                    st.session_state["pending_qa_question"] = q_text

            # Display chat history
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_input = st.chat_input("Ask anything about this receipt (e.g., VAT rate, cheapest item, translation)...")
            active_question = user_input or st.session_state.pop("pending_qa_question", None)

            if active_question:
                st.session_state["chat_history"].append({"role": "user", "content": active_question})
                with st.chat_message("user"):
                    st.markdown(active_question)

                with st.chat_message("assistant"):
                    with st.spinner("Inspecting receipt and reasoning..."):
                        try:
                            engine = build_engine(
                                backend_mode=backend_mode,
                                api_base_url=api_base_url,
                                api_key=api_key,
                                api_model=api_model,
                                local_model_id=local_model_id,
                                min_pixels=min_pixels,
                                max_pixels=max_pixels,
                            )
                            prior_turns = st.session_state["chat_history"][:-1]
                            answer, qa_elapsed = engine.ask(
                                image=active_image,
                                extraction=ext,
                                question=active_question,
                                history=prior_turns if prior_turns else None,
                            )
                            full_reply = f"{answer}\n\n*Answered in {qa_elapsed:.2f}s*"
                            st.markdown(full_reply)
                            st.session_state["chat_history"].append(
                                {"role": "assistant", "content": full_reply}
                            )
                        except Exception as exc:
                            err_msg = f"Q&A request failed: {exc}"
                            st.error(err_msg)
                            st.session_state["chat_history"].append(
                                {"role": "assistant", "content": err_msg}
                            )

            if st.session_state["chat_history"]:
                if st.button("Clear Conversation", width="content"):
                    st.session_state["chat_history"] = []
                    st.rerun()

    # ---- TAB 4: CORD-v2 Benchmark Results ----
    with tab_bench:
        summary_json_path = EVAL_RESULTS_DIR / "metrics_summary.json"
        summary_csv_path = EVAL_RESULTS_DIR / "metrics_summary.csv"
        if not summary_json_path.exists():
            st.info(
                "No CORD-v2 evaluation results found yet. Run:\n\n"
                "```bash\npython eval/run_cord_eval.py --num_samples 30\n```"
            )
        else:
            with open(summary_json_path, "r", encoding="utf-8") as fh:
                bench = json.load(fh)

            b_cols = st.columns(4)
            b_cols[0].metric("Samples", str(bench["num_samples"]))
            b_cols[1].metric("Total Exact Match", f"{bench['fields']['total']['exact_match_pct']:.1f}%")
            b_cols[2].metric("Overall Micro-F1", f"{bench['micro_f1_pct']:.1f}%")
            b_cols[3].metric("Avg Latency", f"{bench['avg_latency_sec']:.2f}s")

            if summary_csv_path.exists():
                st.markdown("#### Metrics Summary Table")
                st.dataframe(pd.read_csv(summary_csv_path), width="stretch", hide_index=True)

            for title, fname in [
                ("Field-Level Accuracy & F1", "accuracy_by_field.png"),
                ("Inference Latency Distribution", "latency_distribution.png"),
                ("Qualitative Visual Grounding Showcase (2×2 Grid)", "sample_grid.png"),
            ]:
                chart_path = EVAL_RESULTS_DIR / fname
                if chart_path.exists():
                    st.markdown(f"#### {title}")
                    st.image(str(chart_path), width="stretch")
