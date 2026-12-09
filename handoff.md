# ReceiptLens model comparison handoff

**Course** · Introduction to Computer Vision
**Topic** · Option 5 — Document Understanding
**Research question** · How accurately and quickly do Qwen2.5-VL-3B-Instruct and LLaVA-NeXT 7B read the same photographed receipts?

ReceiptLens uses Qwen to extract items and totals from receipt images. The application then checks the arithmetic and shows the results beside the photo. Qwen2.5-VL-3B-Instruct is our selected application model and the Qwen2.5-VL family is our in-depth study. The Vercel site sends scans to the Mac through a protected relay. Ollama runs the downloaded 4-bit model on the Mac. LLaVA is the second model for the literature survey and the experimental baseline.

## What the course asks for

| Part | Weight | What we will submit |
| --- | ---: | --- |
| A. Multimodal and VLM overview | 20% | Explain multimodal inputs, early/late fusion, and how VLM tasks differ from image classification and object detection. Define contrastive learning, image–text matching, captioning, and VQA. Survey Qwen and LLaVA, including components, visual–language fusion, training data and stages, strengths, and limitations. |
| B. In-depth model study | 20% | Diagram Qwen’s vision encoder, visual merger, and language decoder. Trace the receipt image and prompt through the model to structured text. Explain training and cross-modal alignment using the technical report. |
| C. Practical application | 40% | Demonstrate a working receipt scan using Qwen. Describe the input data, show the photo and extracted fields, and demonstrate a matching total and a discrepancy. Use the paired benchmark as supporting evidence. |
| D. Report and presentation | 20% | Present the findings and limitations, run the app demo, and prepare to answer questions. Submit a PDF report, a working demo with source code, and presentation slides. |

The brief requires a survey of at least two models and a practical application using a model studied in depth. The head-to-head experiment is our way of supporting the comparison with measured evidence. The brief lists both Qwen2.5-VL and Qwen3-VL. Our selected model is Qwen2.5-VL-3B-Instruct.

## Models and architecture

| | Qwen2.5-VL-3B-Instruct | LLaVA-NeXT Mistral 7B |
| --- | --- | --- |
| Model ID | `Qwen/Qwen2.5-VL-3B-Instruct` (Ollama app tag `qwen2.5vl:3b`) | `llava-hf/llava-v1.6-mistral-7b-hf` |
| Image path | A vision transformer encodes patches at dynamic resolution. A merger projects groups of adjacent patches into the language decoder’s embedding space. | CLIP vision encoder extracts features from the processed image. A projection module maps those features into the Mistral language model’s embedding space. |
| Training to explain | Use the family report to explain staged multimodal training and instruction tuning, including document and grounding tasks. Record the Ollama tag and quantization. | Explain visual feature alignment and multimodal instruction tuning. Verify training claims for the specific LLaVA-NeXT release and cite what the authors document. |
| Question to test | How often does it read the printed final total and preserve item names? | Does this checkpoint return similarly accurate totals and item names under the same task and run conditions? |

For the Qwen diagram, draw **photo → vision encoder → visual merger → decoder with the text prompt → generated JSON**. Then draw **JSON parsing → arithmetic checks → receipt screen** outside the model. Use request timings and token counts when available. The diagram explains the model family architecture.

Sources for the report are the [Qwen2.5-VL technical report](https://arxiv.org/html/2502.13923v1), [Qwen2.5-VL-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [LLaVA-NeXT checkpoint card](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf), [Ollama 3B model card](https://ollama.com/library/qwen2.5vl:3b), and [CORD-v2 dataset card](https://huggingface.co/datasets/naver-clova-ix/cord-v2).

## Partner task — Run the paired benchmark

1. Create a new Colab notebook with a free GPU runtime. Use Transformers to load Qwen2.5-VL-3B-Instruct and LLaVA-NeXT, one model at a time. Record checkpoint IDs, GPU, and package versions. This benchmark needs no paid API calls.
2. Use the same eight labeled CORD-v2 test receipts for both models. The [labeled receipt ZIP](eval/colab_receipts.zip) contains the images and `labels.json` with the expected totals in IDR and one name per purchased row. Keep receipt IDs paired across models.
3. Use the same task prompt for both models: “Read the receipt. Return only JSON with `total_idr` as the printed final total in whole rupiah and `items` as the printed item names, one per purchased row. Preserve repeated rows. Omit headings, tax, totals, and payment lines.” Use a 256-token output budget, deterministic decoding, and 4-bit NF4 weights with FP16 compute for both models. Use each model’s image processor and chat template.
4. Export and send back your notebook plus `summary.csv`, `per_receipt.csv`, and `run_info.json`. Review the raw output next to the source image for at least two meaningful errors. Record the receipt ID, expected result, actual result, and what appears to have failed.
5. Make two slides or report figures. Use a grouped bar chart for accuracy and JSON metrics, and a separate chart for median generation time in seconds. Add the sample size and GPU to the caption.

| Metric | How to read it |
| --- | --- |
| Final total exact accuracy | Share of receipts with the exact printed grand total in whole IDR. Report counts as well as percentages. |
| Item-count accuracy | Share with the correct number of purchased rows. An item printed with quantity 2 still counts as one row. |
| Item-name micro-F1 | Exact name matches after normalization, aggregated across receipts. Repeated names are counted by frequency. |
| Valid JSON rate | Share of responses from which your parser accepts a JSON object with the required keys and types. |
| Median generation time | Time generation on the same Colab GPU. Synchronize before and after generation and exclude preprocessing and downloads. |

**Results status:** The labeled inputs are ready. Your notebook and a completed paired run are still needed before filling in any scores. This is an eight-image pilot. Separately test a Vietnamese receipt with a quantity of two and a printed line total of 6,000₫. Record whether the model preserves both the quantity and the printed amount. Report the language, runtime and known precision. The benchmark uses the same Qwen checkpoint family as the app, with different 4-bit formats. Keep Colab generation time separate from live Vercel response time. These measurements cover extraction of total and names. Evaluate grounding, quantities, and arithmetic checks separately in the app demo.

## Live demo and dashboard

- **Public app:** Open [ReceiptLens on Vercel](https://receiptlens-coral.vercel.app/) on a phone. Scans go through an authenticated relay to Ollama on the Mac, using `qwen2.5vl:3b` (Q4_K_M). The model runs locally with no per-scan model API charge.
- **Presenter dashboard:** Open the [local dashboard](http://127.0.0.1:8002/) on the Mac while submitting a scan from the phone. Click through the architecture infographic and show the live scan timeline, event log, timing and token charts, extracted fields, and arithmetic checks. The diagram explains Qwen’s internal stages. The live measurements come from the app pipeline and Ollama’s request metrics.
- **Verified demo:** A Highlands Coffee scan submitted through Vercel matched the printed total and took about 26 seconds for inference in that run. Use this as a smoke-test result. The paired benchmark scores are still pending.
- **Before presenting:** Keep the Mac awake and the scanner, Ollama, relay, dashboard, and tunnel running. If the temporary tunnel address changes, update Vercel’s production relay URL and redeploy before testing again.

## Demo and submission checklist

- **Partner:** Return benchmark files, two annotated failure examples, and a short LLaVA architecture and training summary.
- **Zaiden:** Prepare the Qwen diagram and ReceiptLens demo. Show a matching receipt and explain a quantity example such as two teas printed as one 6,000₫ line. Use a public or redacted example. Keep the Mac, Ollama, scanner, relay, and tunnel running during the public demo.
- **Together:** Assemble the report around Parts A–D, cite models and datasets, and link the source and benchmark notebook. Keep sample-level results with the report so the charts can be reproduced. Confirm the final app scan and keep a screenshot or recording as a demo fallback.
