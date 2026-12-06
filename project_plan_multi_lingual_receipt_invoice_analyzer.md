# Project Specification: Multi-Lingual Receipt & Invoice Analyzer (Qwen2.5-VL)

## 1. Objective
Build a complete, production-ready Computer Vision course project demonstrating **Document Understanding** using **Qwen2.5-VL**. The deliverables include:
1. A modular Python backend supporting both **local Hugging Face inference** (`Qwen/Qwen2.5-VL-3B-Instruct`) and an **OpenAI-compatible API backend** (for fast live-demo fallback).
2. An automated **evaluation script** benchmarking the model on the `naver-clova-ix/cord-v2` receipt dataset (computing Field-level Exact Match, F1, and Latency).
3. A polished, minimalist **Streamlit web application** featuring structured JSON/table extraction, bounding-box visual grounding, arithmetic verification, and interactive document Q&A.
4. Generated evaluation charts and sample visual outputs ready to drop into a PDF report and presentation slides.

---

## 2. Tech Stack & Dependencies
- **Python:** 3.11+
- **VLM & ML:** `torch`, `transformers`, `accelerate`, `qwen-vl-utils`, `datasets`, `openai` (for API mode)
- **Vision & UI:** `streamlit`, `Pillow`, `opencv-python`, `pandas`, `matplotlib`, `pydantic`
- **Config & Testing:** `python-dotenv`, `pytest`

---

## 3. Target Repository Structure
```text
vlm-receipt-analyzer/
├── app.py                     # Main Streamlit UI
├── requirements.txt
├── .env.example               # API_BASE_URL, API_KEY, MODEL_NAME
├── README.md                  # Setup & usage instructions
├── src/
│   ├── __init__.py
│   ├── config.py              # Model paths, pixel limits (min_pixels/max_pixels), defaults
│   ├── schema.py              # Pydantic schemas for ReceiptData & BoundingBox
│   ├── prompts.py             # Structured extraction, grounding, and Q&A prompts
│   ├── vlm_engine.py          # Unified wrapper: LocalHFBackend & OpenAICompatBackend
│   ├── visualizer.py          # Draws labeled bounding boxes on PIL images
│   └── verifier.py            # Arithmetic check (sum of line items vs. subtotal/total)
├── eval/
│   ├── run_cord_eval.py       # Evaluates N samples from naver-clova-ix/cord-v2 test split
│   ├── metrics.py             # Normalized string match, numeric match, Precision/Recall/F1
│   └── generate_charts.py     # Exports clean white-background PNG charts for the report
├── data/
│   ├── real_samples/          # Folder for 10-15 real-world phone photos (VN/EN receipts)
│   └── eval_results/          # Saved JSON predictions, CSV summary, and PNG plots
└── tests/
    └── test_verifier.py       # Unit tests for JSON parsing & arithmetic verification
```

---

## 4. Phase-by-Phase Execution Plan

### Phase 1: Project Scaffolding & Environment Setup
1. Initialize the directory structure above and create `requirements.txt` and `.env.example`.
2. In `src/config.py`, configure:
   - Default local model: `Qwen/Qwen2.5-VL-3B-Instruct`
   - Image resolution controls (`min_pixels = 256 * 28 * 28`, `max_pixels = 1024 * 28 * 28`) to leverage Qwen2.5-VL's Naive Dynamic Resolution without running out of memory on 16GB unified memory / T4 GPUs.
   - Automatic device detection (`mps` on Apple Silicon, `cuda` if available, else `cpu`).
3. Verify imports and environment setup.

### Phase 2: Core VLM Engine, Schemas & Verification Logic
1. **`src/schema.py`**: Define Pydantic models:
   - `LineItem(name: str, qty: float | None, unit_price: float | None, total_price: float | None)`
   - `GroundedField(value: str | None, bbox_2d: list[int] | None)` — coordinates in `[x1, y1, x2, y2]`
   - `ReceiptExtraction(merchant: GroundedField, date: GroundedField, currency: str | None, items: list[LineItem], subtotal: GroundedField, tax: GroundedField, total: GroundedField, language: str)`
2. **`src/prompts.py`**: Write strict, deterministic prompts:
   - **Extraction + Grounding Prompt**: Instructs Qwen2.5-VL to return ONLY valid JSON matching `ReceiptExtraction`, including `bbox_2d` coordinates for `merchant`, `date`, `subtotal`, `tax`, and `total`. Supports English and Vietnamese receipts.
   - **Document Q&A Prompt**: Takes the image + extracted JSON context + user question to answer accurately (e.g., *"Which item is most expensive?"*, *"What is the VAT rate?"*).
3. **`src/vlm_engine.py`**: Implement a clean `VLMEngine` class with two interchangeable backends:
   - `local`: Loads `Qwen2_5_VLForConditionalGeneration` and `AutoProcessor` using `qwen_vl_utils.process_vision_info`.
   - `api`: Uses the `openai` client with base64-encoded images so any OpenAI-compatible gateway serving `Qwen2.5-VL` works out of the box.
   - Include robust JSON extraction (strip markdown fences, regex fallback) and inference latency tracking (`elapsed_sec`).
4. **`src/visualizer.py`**: Draw clean, color-coded bounding boxes and readable labels onto the receipt image using PIL/OpenCV. Handle coordinate scaling safely if the model returns normalized `[0–1000]` vs. pixel coordinates.
5. **`src/verifier.py`**: Implement an arithmetic sanity checker that sums `items[].total_price`, compares against `subtotal`/`total`, and returns a structured status (`MATCH`, `MISMATCH`, or `INSUFFICIENT_DATA`) with the exact delta.
6. Write and run `tests/test_verifier.py` to confirm parsing and math logic pass.

### Phase 3: Benchmark Evaluation Pipeline (`CORD-v2`)
1. **`eval/run_cord_eval.py`**:
   - Load the `test` split of `naver-clova-ix/cord-v2` via Hugging Face `datasets` (default `--num_samples 30` for fast runs, configurable up to `100`).
   - Parse ground-truth fields (`total.total_price`, `sub_total.subtotal_price`, `sub_total.tax_price`, and menu item count) from `gt_parse`.
   - Run `VLMEngine` on each sample, save raw predictions to `data/eval_results/predictions.json`, and log per-sample latency.
2. **`eval/metrics.py`**:
   - Normalize currency strings (strip symbols, spaces, commas/dots appropriately) and compute **Field-Level Exact Match Accuracy**, **Item Count Accuracy**, **JSON Validity Rate**, and **Average Latency**.
   - Export summary metrics to `data/eval_results/metrics_summary.csv`.
3. **`eval/generate_charts.py`**:
   - Generate clean, minimalist, white-background matplotlib charts (300 DPI) saved to `data/eval_results/`:
     - `accuracy_by_field.png` (Bar chart of Exact Match % per field)
     - `latency_distribution.png` (Histogram/boxplot of inference time)
     - `sample_grid.png` (2x2 visual showcase of receipts with predicted bounding boxes)

### Phase 4: Streamlit Web Application (`app.py`)
Design a clean, minimalist white-theme UI with zero clutter:
1. **Sidebar**:
   - Backend selector (`API Mode` / `Local Qwen2.5-VL-3B`)
   - API Base URL / Key / Model inputs (pre-filled from `.env` if present)
   - Quick-load sample selector (loads sample images from `data/real_samples/`)
2. **Main Workspace (2-Column Layout)**:
   - **Left Column**: Image uploader (JPG/PNG/WEBP) + toggle between **Original Image** and **Grounded Image (Bounding Boxes)** + inference latency badge.
   - **Right Column (Tabs)**:
     - **Tab 1 — Structured Data**: Metric cards for *Merchant*, *Date*, *Total*, and *Arithmetic Check Badge* (Green = Verified, Red = Mismatch), followed by a clean `st.dataframe` of line items and **Download JSON / CSV** buttons.
     - **Tab 2 — Raw JSON**: Pretty-printed JSON output from the VLM.
     - **Tab 3 — Document Q&A**: Chat interface (`st.chat_message`) to ask follow-up questions about the uploaded receipt, with 3 one-click starter question buttons.

### Phase 5: Final Verification & Polish
1. Run `pytest` on `tests/`.
2. Run a smoke test of `eval/run_cord_eval.py --num_samples 5` to verify end-to-end dataset loading, inference, metric calculation, and chart generation.
3. Launch `streamlit run app.py` and verify all tabs, bounding box rendering, JSON/CSV downloads, and Q&A work without runtime errors.
4. Update `README.md` with exact run commands for both Local and API modes.