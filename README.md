# Multi-Lingual Receipt & Invoice Analyzer (Qwen2.5-VL)

A complete Computer Vision course project demonstrating end-to-end **Document Understanding** with **Qwen2.5-VL**: structured JSON/table extraction, 2D bounding-box visual grounding, multi-lingual currency parsing & arithmetic verification, interactive visual Document Q&A, and automated benchmarking on **`naver-clova-ix/cord-v2`**.

---

## Key Capabilities

- **Interchangeable VLM Engine (`src/vlm_engine.py`)**
  - **Local Hugging Face Mode**: Runs `Qwen/Qwen2.5-VL-3B-Instruct` locally with automatic device selection (`MPS` on Apple Silicon, `CUDA`, or `CPU`) and Naive Dynamic Resolution (`min_pixels = 256×28×28`, `max_pixels = 1024×28×28`) tailored for 16 GB unified memory / T4 GPUs.
  - **OpenAI-Compatible API Mode**: Works seamlessly with DashScope, vLLM, OpenRouter, Together, Ollama, LM Studio, or OpenAI using base64-encoded images for fast live-demo fallback.
- **Visual Grounding (`src/visualizer.py`)**
  - Maps Qwen2.5-VL's `smart_resize` pixel coordinates (and `[0–1000]` normalized coordinates) accurately back to original image dimensions and draws color-coded, collision-avoiding bounding boxes for `Merchant`, `Date`, `Subtotal`, `Tax / VAT`, `Discount`, and `Total`.
- **Multi-Lingual Arithmetic Verification (`src/verifier.py`)**
  - Parses US/UK (`$12.50`, `1,234.56`), Vietnamese (`45.000đ`, `1.250.000 VND`), Indonesian (`Rp 35.000,-`), and European (`1.234,50 €`) currency formats.
  - Cross-checks `Σ items == subtotal`, `subtotal + tax - discount == total` (handling both tax-exclusive and tax-inclusive receipts), and per-item `qty × unit_price == total_price`, reporting `MATCH`, `MISMATCH`, or `INSUFFICIENT_DATA` with the exact numerical delta (`Δ`).
- **Automated `CORD-v2` Benchmark & 300 DPI Report Charts (`eval/`)**
  - Benchmarks on `naver-clova-ix/cord-v2` (`test` split), computing Field-Level Exact Match, Precision/Recall/F1, Item Count Accuracy & MAE, JSON Validity Rate, Arithmetic Consistency Rate, and Latency statistics.
  - Exports publication-ready white-background 300 DPI PNG charts (`accuracy_by_field.png`, `latency_distribution.png`, `sample_grid.png`).
- **Minimalist Streamlit Web App (`app.py`)**
  - Two-column white-theme workspace with Original vs. Grounded image toggle, latency & language badges, structured metrics & verification breakdown, CSV/JSON downloads, multi-turn Document Q&A with starter prompts, and an integrated CORD-v2 Benchmark viewer tab.

---

## Repository Structure

```text
.
├── app.py                        # Minimalist Streamlit web application
├── requirements.txt              # Python dependencies
├── .env.example                  # API & model environment template
├── README.md                     # Setup, architecture & run instructions
├── src/
│   ├── __init__.py
│   ├── config.py                 # Model paths, dynamic resolution limits, device detection
│   ├── schema.py                 # Pydantic schemas (ReceiptExtraction, GroundedField, LineItem)
│   ├── prompts.py                # Deterministic extraction, grounding & Document Q&A prompts
│   ├── vlm_engine.py             # Unified VLMEngine (LocalHFBackend & OpenAICompatBackend)
│   ├── visualizer.py             # Color-coded bounding-box visual grounding renderer
│   └── verifier.py               # Multi-lingual currency parser & arithmetic sanity checker
├── eval/
│   ├── run_cord_eval.py          # Benchmarks N samples from naver-clova-ix/cord-v2 test split
│   ├── metrics.py                # Normalized matching, Precision/Recall/F1, CSV/JSON export
│   └── generate_charts.py        # Exports clean white-background 300 DPI PNG charts
├── scripts/
│   └── generate_demo_samples.py  # Generates realistic VN/EN demo receipts (including mismatch audit)
├── data/
│   ├── real_samples/             # Sample VN/EN receipts & real-world receipt photos
│   └── eval_results/             # Saved predictions.json, metrics_summary.csv, and 300 DPI PNG plots
└── tests/
    └── test_verifier.py          # Unit tests for JSON extraction, schemas, verifier, visualizer & metrics
```

---

## Setup Instructions

### 1. Create a Python 3.11+ Virtual Environment & Install Dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
```

### 2. Configure Environment Variables (Optional — for API Mode)
```bash
cp .env.example .env
# Edit .env with your API_BASE_URL, API_KEY, and MODEL_NAME
```

---

## Running the Project

### Run Unit Tests
```bash
pytest -v tests/
```

### Launch the Customer Mobile Web App (Native-Feel PWA)
Run this on your laptop, then open the printed Wi-Fi URL on your phone (or tap **Share → Add to Home Screen** on iOS Safari / Android Chrome to install it like a native app):

```bash
# Start customer mobile web app using local Qwen2.5-VL-3B on your laptop (MPS/CUDA/CPU)
python -m mobile_app.server --port 8000 --preload

# Optional: run mobile web app backed by your .env OpenAI-compatible API
python -m mobile_app.server --port 8000 --backend api
```

### Launch the Streamlit Dashboard & Benchmark UI
```bash
streamlit run app.py
```
- **Local Mode (`Local Qwen2.5-VL-3B`)**: Select **Local Qwen2.5-VL-3B** in the sidebar. On first run, `Qwen/Qwen2.5-VL-3B-Instruct` is downloaded from Hugging Face and automatically loaded onto `MPS` (Apple Silicon), `CUDA`, or `CPU`.
- **API Mode (`API Mode`)**: Select **API Mode** in the sidebar, enter your OpenAI-compatible `API Base URL`, `API Key`, and `Model Name` (or pre-fill via `.env`), and analyze receipts in real time.

### Live model comparison dashboard

Start the Mac scanner and dashboard in separate terminals from the repository root. Both processes must use the same telemetry database path.

```bash
# Terminal 1. Start Ollama first, with qwen2.5vl:3b downloaded.
RECEIPTLENS_TELEMETRY_DB="$PWD/receiptlens-live.sqlite3" \
  python -m mobile_app.server --host 127.0.0.1 --port 8000 --backend api

# Terminal 2. Open the dashboard at http://127.0.0.1:8002/
RECEIPTLENS_TELEMETRY_DB="$PWD/receiptlens-live.sqlite3" \
  python -m uvicorn mobile_app.dashboard:app --host 127.0.0.1 --port 8002
```

The dashboard shows the Qwen image-to-JSON pipeline, live scan events, and per-model timings and bill-check outcomes. Use **Compare both models** to scan the same input with the Mac model and the configured hosted model. Hosted comparison sends that receipt to the configured provider and may incur an API charge. A bill match measures arithmetic consistency. Use labeled receipts to measure extraction accuracy.

### Deploy ReceiptLens on Vercel

The [public ReceiptLens app](https://receiptlens-coral.vercel.app/) can send requests to the Mac model through an authenticated HTTPS relay. Set `RECEIPTLENS_RELAY_URL` and `RECEIPTLENS_RELAY_TOKEN` in Vercel Production, and configure the same token on the Mac relay. Keep Ollama, the scanner, relay, and tunnel running during testing. If a temporary tunnel address changes, update the production relay URL and redeploy.

For direct hosted inference, set `API_BASE_URL`, `MODEL_NAME`, and `API_KEY` in Vercel Production. Alibaba Cloud users can also set `DASHSCOPE_API_KEY`. Set `MOBILE_DEFAULT_MODEL=local` to prefer the Mac route when both options are configured. Direct cloud scans on Vercel are outside the Mac dashboard’s local event history.

See the [project handoff](handoff.md) for the free Colab comparison using the public Qwen2.5-VL-3B and LLaVA-NeXT checkpoints, and the [receipt recovery case study](receipt-recovery-report.md) for report and slide notes.

### Deploy on Streamlit Community Cloud

Select the `main` branch and `app.py` as the entry point. Community Cloud installs the lightweight dependencies in `requirements.txt`. Enter a DashScope API key in the hosted sidebar for live extraction.

### Use GWAI DeepSeek

In the Streamlit sidebar, select **API Mode**, choose **GWAI DeepSeek**, and enter your provider's key in **API Key**. Requests use `deepseek-v4.1-flash-1017` at `https://1gw.gwai.cloud/v1/messages`. Selecting this provider sends your receipt image to GWAI for analysis.

For Zalo, set `GWAI_API_KEY` in your local `.env`. Set `ZALO_INFERENCE_BACKEND=gwai` to use DeepSeek for receipts and split instructions. To read receipts with your downloaded Qwen model and use DeepSeek for instructions, set `ZALO_INFERENCE_BACKEND=local` and `ZALO_SPLIT_BACKEND=gwai`. In that setup GWAI receives the split request and extracted item names, while the photo stays with the local receipt model.

### Connect a Zalo Bot

Create a bot in [Zalo Bot Platform](https://bot.zaloplatforms.com/). In the Streamlit sidebar, open **Zalo bot configuration** and verify the token. Send the bot a text message and click **Find my private Zalo chat ID** to fill the field automatically. To test, select **API Mode**, enter your inference API key, send a receipt photo to the bot, and click **Test receipt reply**.

For automatic replies, set `ZALO_BOT_TOKEN`, `ZALO_CHAT_ID`, and `API_KEY` in your environment or local `.env`. The worker processes photos from the configured private chat and sends them to the configured inference provider. Run one worker on a machine that stays on:

```bash
python -m scripts.run_zalo_bot
```

In Zalo, say “Start a batch” or send `/batch`, then upload up to 10 receipt photos. The bot waits for your command, including after the tenth photo. Describe how to split the bill in English or Vietnamese, for example, “Chia cho 3 người, người thứ 3 không uống cà phê” or “Split between Mai, Linh, and An; Mai and An had the coffee.” The configured model interprets your request, and the bot calculates the shares from the receipts. If only one unnamed person skips an item, the bot uses the last person number. Send `/split` in Zalo for help.

- `/split 3` splits the bill equally.
- `split for 3 ppl and one is not drink coffee at all` splits coffee among people 1 and 2, with person 3 paying a share of the rest.
- `/split 3; coffee=1,2; pizza=1,3; soda=2` assigns items to selected people.
- `/split 3; percent=50,30,20` or `/split 3; weights=2,1,1` splits shared charges by percentages or weights. Either can be combined with item assignments.
- `/split 3; exact=50000,30000,20000` checks exact shares against the total for a single currency.
- `/done` shows receipt totals. `/cancel` discards the batch. Start a new batch with `/batch`. Sending one photo outside batch mode still produces an individual reply.

Taxes, fees and discounts are shared with the remaining bill. Splits keep currencies separate and report receipts with insufficient data. You can run another split on the same batch until you start a new one. The worker keeps the batch in memory.

To use the downloaded model, install the local dependencies and set `ZALO_INFERENCE_BACKEND=local`. The worker still needs your Zalo token and private chat ID. Photos are fetched from Zalo, and receipt extraction runs on your machine.

The worker uses Zalo long polling for development and demos. Pause it before using the website's polling buttons. Zalo recommends a webhook for a production service. See the [Zalo getUpdates guide](https://docs.zaloplatforms.com/docs/BOT/apis/getUpdates).

### Run the `CORD-v2` Benchmark Evaluation
```bash
# Quick smoke test (5 receipts, local Qwen2.5-VL-3B)
python eval/run_cord_eval.py --num_samples 5 --backend local

# Standard benchmark (30 receipts)
python eval/run_cord_eval.py --num_samples 30 --backend local

# Fast API mode benchmark (up to 100 receipts)
python eval/run_cord_eval.py --num_samples 30 --backend api
```

### Regenerate Report Charts Standalone
```bash
python eval/generate_charts.py --predictions data/eval_results/predictions.json --output_dir data/eval_results
```

---

## Quantitative Benchmark Results (`naver-clova-ix/cord-v2`, `test` split)

Evaluated zero-shot with local **`Qwen/Qwen2.5-VL-3B-Instruct`** on Apple Silicon MPS (`n = 10` test receipts, `min_pixels = 256×28×28`, `max_pixels = 1024×28×28`):

| Metric | Category | Exact Match / Recall | Precision | F1 Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Total Price** | Field | **100.00%** | 90.00% | **94.74%** | 9 |
| **Subtotal** | Field | 87.50% | **100.00%** | **93.33%** | 8 |
| **Tax** | Field | 75.00% | 60.00% | 66.67% | 4 |
| **Item Count** | Structure | 80.00% (MAE: 0.30) | — | 80.00% | 10 |
| **JSON Validity** | Reliability | **100.00%** | — | **100.00%** | 10 |
| **Overall Micro-F1 (Monetary)** | Aggregate | **90.48%** | 86.36% | **88.37%** | 21 |
| **Inference Latency (MPS)** | Performance | Mean: **62.90s** | Median: **60.21s** | P95: **92.47s** | 10 |

### Generated Report Artifacts (`data/eval_results/`)
- `data/eval_results/predictions.json` — Raw and validated per-sample predictions, ground truth, verification results, and latency.
- `data/eval_results/metrics_summary.csv` — Aggregate Precision, Recall, F1, Exact Match, JSON Validity, and Latency table.
- `data/eval_results/accuracy_by_field.png` — 300 DPI grouped bar chart of Exact Match and F1 per field.
- `data/eval_results/latency_distribution.png` — 300 DPI histogram and boxplot of per-receipt inference latency.
- `data/eval_results/sample_grid.png` — 300 DPI 2×2 qualitative showcase with predicted bounding boxes.

![Field-Level Accuracy & F1](data/eval_results/accuracy_by_field.png)
![Inference Latency Distribution](data/eval_results/latency_distribution.png)
![Qualitative Visual Grounding Showcase](data/eval_results/sample_grid.png)
