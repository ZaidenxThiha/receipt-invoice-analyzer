# Vietnamese receipt test set

Held-out receipts for measuring extraction accuracy and speed. Use it to compare
models, resolutions and fine-tunes. **Never train on these receipts.**

Photos and labels in this folder are git-ignored because real receipts carry
personal data (customer names, phone numbers). Only this README is committed.

```
data/vn_testset/
  images/vn_001.jpg      upright JPEG, EXIF removed
  labels/vn_001.json     ground truth, scored only when "verified": true
```

## Workflow

```bash
python eval/vn_testset.py add ~/Desktop/receipts/*.jpg --tags thermal,crumpled
python eval/vn_testset.py redact vn_002 0.10 0.85 0.60 0.89   # optional: black out a name line
python eval/vn_testset.py draft --backend api                 # model pre-fills the labels
# open each labels/*.json next to its photo, fix every row, set "verified": true
python eval/vn_testset.py status
python eval/vn_testset.py run --backend api --name baseline-api
python eval/vn_testset.py compare baseline-api some-other-run
```

Results go to `data/eval_results/vn_testset/<run>/` (`summary.json`, `per_receipt.csv`,
and `predictions.json`, which is git-ignored).

## Label format

```json
{
  "id": "vn_001",
  "image": "vn_001.jpg",
  "verified": true,
  "tags": ["thermal", "crumpled", "amount-below-name"],
  "currency": "VND",
  "merchant": "BẾP THÁI NHÀ PIPU",
  "date": "06/08/2026",
  "items": [
    {"name": "XIÊN HEO NƯỚNG", "qty": 1, "total_price": 64000},
    {"name": "TRÀ ĐÁ", "qty": 2, "total_price": 6000}
  ],
  "subtotal": 667000,
  "tax": null,
  "discount": null,
  "total": 667000,
  "notes": ""
}
```

## Labelling rules

- **One item per printed row**, top to bottom. Repeated rows (three "TRÀ ĐÁ x2" lines)
  stay separate rows; the app's grouping is not part of the label.
- `total_price` is the **printed amount of that row**, as a whole number of đồng
  (`6,000` → `6000`). Never multiply by `qty`.
- `qty` is the printed quantity (`x2` → 2); write the name without the `x2`.
- Names keep their Vietnamese accents exactly as printed. Scoring pairs items by amount
  plus an accent-insensitive name match, and reports exact-accent names separately.
- `subtotal`, `tax`, `discount`, `total`: the printed amount, or `null` if the receipt
  does not print that line. A model that invents a value for a missing line is scored wrong.
- `date`: as printed; only the d/m/y part is compared.
- **Tags** describe what makes a receipt hard, so results can be broken down by them.
  Suggested: `thermal`, `crumpled`, `faded`, `angled`, `low-light`, `long`,
  `amount-below-name`, `handwritten`, `printed-invoice`, `supermarket`, `restaurant`.

## What a good test set looks like

- 50–100 receipts, from many different shops rather than many bills from one shop.
- A mix of restaurant, café, supermarket and printed VAT invoices.
- Photos as people really take them: angled, crumpled, shadowed, with background.
- Decide which receipts belong to the test set **before** collecting training data,
  and keep them out of any fine-tuning set.

## Metrics

| Metric | Meaning |
|---|---|
| Receipt fully correct % | every item and every field right: the strictest number |
| All items correct % | every row found, with the right amount, nothing extra |
| Item F1 % | rows matched on amount and name |
| Item amount F1 % | amounts read correctly, ignoring which row they belong to: the gap to Item F1 shows pairing errors |
| Item name exact % | of matched rows, names correct including accents |
| Field correct % | merchant, date, subtotal, tax, discount, total (absent in both counts as correct) |
| Latency mean / p95 | seconds per receipt, including the amount re-read step when it runs |
