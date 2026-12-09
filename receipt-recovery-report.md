# ReceiptLens receipt amount recovery

## Report text

ReceiptLens uses Qwen2.5-VL-3B through Ollama in 4-bit on a Mac. It verifies extracted line amounts against the printed bill. On a Vietnamese receipt with 11 purchase rows, the first extraction doubled three tea line amounts and assigned the adjacent row’s amount to one mango sticky rice line. The amount-column re-read correctly read the remaining amounts but omitted one of two adjacent 70,000₫ entries.

When the second pass is one entry short, ReceiptLens tries each possible gap while keeping the original amount for the row at that position. When it returns one extra entry, ReceiptLens tries removing each candidate entry. The app accepts a correction only when exactly one distinct corrected receipt passes the exact arithmetic checks. This recovery uses the output of the existing re-read and requires no additional model request.

## Single-receipt results

| Measure | Before | After |
| --- | ---: | ---: |
| Correct item rows under the evaluator’s matching rules | 7/11 | 11/11 |
| Printed-field checks in the evaluator | Passed | Passed |
| Trà đá ×2, each of three rows | 12,000₫ | 6,000₫ |
| Two Xôi xoài rows | 6,000₫ + 70,000₫ | 70,000₫ + 70,000₫ |
| Sum of extracted rows | 621,000₫ | 667,000₫ |
| Warm processing time | 22.71 s | 27.50 s |

The printed total was **667,000₫**. The updated cold run took **41.71 s**. Warm timings are individual runs on the same Mac, and they exclude the phone upload and Vercel relay. The upgraded run reproduced **6 of 11 item names exactly**. The arithmetic check cannot detect spelling and accent errors. It also cannot establish that every amount is assigned to the right row when different assignments produce the same sum. These figures are from one receipt and should be reported as a case study alongside a separate held-out evaluation.

Local evidence: [before, warm](data/eval_results/vn_testset/ollama3b-app-2/summary.json), [after, warm](data/eval_results/vn_testset/ollama3b-offbyone-warm/summary.json), and [after, cold](data/eval_results/vn_testset/ollama3b-offbyone/summary.json).

## Slide copy

**Title** — Recovering a missing receipt amount

- Qwen’s second pass returned 10 amounts for an 11-row receipt.
- ReceiptLens tried each possible gap and accepted the unique correction that reconciled the bill.
- Correct rows improved from **7/11 to 11/11**, and the sum matched **667,000₫**.
- Warm processing time rose from **22.7 s to 27.5 s**. Exact item spelling remained **6/11**.

**Caption for a before-and-after chart** — One Vietnamese receipt, same Mac and Ollama Qwen2.5-VL-3B model. Row correctness uses the evaluator’s matching rules. Exact item spelling is measured separately.

**Suggested demo** — Show the amount column and the three printed 6,000₫ tea lines on a redacted receipt. Then show the reconciled total and the accepted review in the local dashboard.
