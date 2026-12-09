# ReceiptLens: Multi-Lingual Receipt & Invoice Analyzer

A computer-vision course project for document understanding with Qwen vision-language models. ReceiptLens reads a receipt photo and returns structured JSON. It locates key fields with bounding boxes, parses multi-lingual currency amounts, checks the bill arithmetic, and answers follow-up questions about the receipt.

Two models can read a receipt, chosen per scan in the phone app:

| Choice | Model | Runs on |
| :--- | :--- | :--- |
| `local` | Qwen2.5-VL 3B (`qwen2.5vl:3b`) | Ollama on the Mac, free |
| `cloud` | Qwen3-VL Plus (`qwen3-vl-plus`) | Qwen Cloud (Alibaba Cloud) API |

---

## Key Capabilities

- **Model engine (`src/vlm_engine.py`)**: one OpenAI-compatible client for both models. It sends a base64 image with a compact JSON prompt and repairs cut-off or malformed answers. It converts Qwen3-VL's 0–1000 box coordinates back to pixels.
- **Visual grounding (`src/visualizer.py`)**: draws color-coded, collision-avoiding boxes for Merchant, Date, Subtotal, Tax / VAT, Discount and Total.
- **Multi-lingual arithmetic verification (`src/verifier.py`)**:
  - **Amount formats:** parses US/UK (`$12.50`), Vietnamese (`45.000đ`, `1.250.000 VND`), Indonesian (`Rp 35.000,-`) and European (`1.234,50 €`) amounts.
  - **Bill checks:** checks that the items add up to the subtotal and that subtotal + tax − discount equals the total. Each line's quantity × unit price must equal its amount.
- **Phone app (`mobile_app/`)**: an installable web app (PWA) with a model picker, grounded image, item categories, a bill check and receipt Q&A.
- **Live model dashboard (`mobile_app/dashboard.py`)**:
  - **Comparison:** compares the two models on computer-vision results (key fields found, fields located with a box, line items, bill checks) and on time per stage.
  - **Compare both:** runs one receipt through both models side by side.
- **Vietnamese test set (`eval/vn_testset.py`)**: labels real receipts and scores a model against them.

---

## Repository Structure

```text
.
├── requirements.txt              # Python dependencies
├── pyproject.toml                # Dependencies and the Vercel entry point
├── vercel.json                   # Vercel settings (region sin1)
├── .env.example                  # Model and API settings template
├── src/
│   ├── config.py                 # Settings loaded from environment variables
│   ├── schema.py                 # Pydantic schemas (ReceiptExtraction, GroundedField, LineItem)
│   ├── prompts.py                # Extraction and receipt Q&A prompts
│   ├── vlm_engine.py             # VLMEngine and OpenAICompatBackend
│   ├── image_io.py               # Photo orientation and resizing
│   ├── amounts.py                # Currency amount parsing
│   ├── item_categories.py        # Line-item categories
│   ├── visualizer.py             # Bounding-box renderer
│   └── verifier.py               # Arithmetic checks
├── mobile_app/
│   ├── server.py                 # Phone app backend (scan, ask, samples)
│   ├── relay.py                  # Authenticated relay from Vercel to the Mac model
│   ├── telemetry.py              # Per-scan timing and results (SQLite)
│   ├── dashboard.py              # Model comparison dashboard
│   ├── item_review.py            # Line-amount review and grouping
│   ├── static/                   # Phone app front end
│   └── dashboard_static/         # Dashboard front end
├── eval/
│   ├── vn_testset.py             # Vietnamese receipt test set: add, draft, run, compare
│   ├── vn_metrics.py             # Scoring for the Vietnamese test set
│   └── metrics.py                # Field matching and Precision/Recall/F1 helpers
├── scripts/
│   └── generate_demo_samples.py  # Generates VN/EN demo receipts
├── data/
│   ├── real_samples/             # Example receipts shown in the app
│   └── eval_results/             # Saved benchmark results and charts
└── tests/                        # Unit tests
```

---

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp -n .env.example .env
```

For the hosted model, set `API_BASE_URL`, `MODEL_NAME`, and `API_KEY` in `.env` using your provider’s settings. For Qwen3-VL Plus, set `MODEL_NAME=qwen3-vl-plus` and use the endpoint for your account’s region.

For the local model, install [Ollama](https://ollama.com/) and download the model:

```bash
ollama pull qwen2.5vl:3b
```

### Run the tests
```bash
pytest -q
```

---

## Running the Project

### Phone app

```bash
python -m mobile_app.server --port 8000
```

Open the printed Wi-Fi address on your phone while it is on the same network. To install the PWA, open the public HTTPS URL and use your browser’s **Add to Home Screen** or **Install app** command. The **Model** picker lets you choose between available model routes.

### Live model comparison dashboard

Start the scanner and the dashboard from the repository root. Set the same telemetry database path in both terminals.

```bash
# Terminal 1. Start Ollama first.
RECEIPTLENS_TELEMETRY_DB="$HOME/.receiptlens-live.sqlite3" \
  python -m mobile_app.server --host 127.0.0.1 --port 8000

# Terminal 2. Open the dashboard at http://127.0.0.1:8002/
RECEIPTLENS_TELEMETRY_DB="$HOME/.receiptlens-live.sqlite3" \
  python -m uvicorn mobile_app.dashboard:app --host 127.0.0.1 --port 8002
```

The dashboard shows live scan events and compares the two models:
- **Model cards:** median scan time for each model.
- **Head-to-head bars:** the computer-vision results side by side.
- **Time per stage:** where each model's scan time goes.
- **Recent scans:** a chart of the latest scan times.
- **Compare both models:** scans the same receipt with both models.

The dashboard compares scans recorded by the Mac scanner. A comparison using Qwen Cloud sends the receipt to the configured API and may incur charges. Bill checks measure arithmetic consistency. Use labeled receipts to measure extraction accuracy.

### Deploy on Vercel

The [public ReceiptLens app](https://receiptlens-coral.vercel.app/) runs in the `sin1` (Singapore) region. Set these Vercel Production variables:

- **For Qwen3-VL Plus:** `API_BASE_URL`, `MODEL_NAME`, and `API_KEY` (as a secret).
- **For the Mac model:** `RECEIPTLENS_RELAY_URL` and `RECEIPTLENS_RELAY_TOKEN`. Use the same token on the Mac relay, and keep Ollama, the scanner, the relay and the tunnel running.

Start the relay on the Mac with `RECEIPTLENS_RELAY_TOKEN` set, and point your HTTPS tunnel to port 8001. If the tunnel URL changes, update `RECEIPTLENS_RELAY_URL` on Vercel.

```bash
python -m uvicorn mobile_app.relay:app --host 127.0.0.1 --port 8001
```

Then deploy:

```bash
vercel deploy --prod
```

The phone app shrinks photos to about 1.3 MP before upload, which keeps scans fast on mobile connections.

### Vietnamese test set

```bash
python eval/vn_testset.py status
python eval/vn_testset.py run --name qwen3-vl-plus
```

See the [Vietnamese test-set guide](data/vn_testset/README.md) for the label format and scoring procedure. The run command uses the model configured in `.env`. Real receipt photos and labels contain personal data and are not committed.

---

## Earlier CORD-v2 Benchmark

These archived results are from an earlier zero-shot run of Qwen2.5-VL 3B on 10 CORD-v2 test receipts. They predate the current scanner and are separate from the Vietnamese test-set comparison.

| Metric | Category | Exact Match / Recall | Precision | F1 Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Total Price** | Field | **100.00%** | 90.00% | **94.74%** | 9 |
| **Subtotal** | Field | 87.50% | **100.00%** | **93.33%** | 8 |
| **Tax** | Field | 75.00% | 60.00% | 66.67% | 4 |
| **Item Count** | Structure | 80.00% (MAE: 0.30) | — | 80.00% | 10 |
| **JSON Validity** | Reliability | **100.00%** | — | **100.00%** | 10 |
| **Overall Micro-F1 (Monetary)** | Aggregate | **90.48%** | 86.36% | **88.37%** | 21 |

Saved outputs are in `data/eval_results/`.

![Field-Level Accuracy & F1](data/eval_results/accuracy_by_field.png)
![Qualitative Visual Grounding Showcase](data/eval_results/sample_grid.png)
