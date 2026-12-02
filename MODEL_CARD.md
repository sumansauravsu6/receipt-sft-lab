# Model Card: Receipt SFT Lab Checkpoints

## Model details

The original and expanded checkpoints are full fine-tunes of
`google/flan-t5-small` at the revision pinned in
[`receipt_lab.py`](receipt_lab.py). The original checkpoint targets subtotal,
tax, and total extraction from annotated OCR text. The expanded checkpoint uses
the same task plus a separate total-only task from SROIE-derived examples.

Weights are not committed to this repository. Train them locally before using
the demo.

## Intended use

- Research into supervised fine-tuning for narrow document extraction.
- Comparison with deterministic extraction rules and prompted baselines.
- Local prototyping with human review.
- Education and reproducibility demonstrations.

## Out-of-scope use

- Autonomous financial, tax, reimbursement, or accounting decisions.
- High-stakes extraction without OCR evaluation and human review.
- Production use without merchant-, geography-, image-, and OCR-specific
  validation.
- A claim of production accuracy, cost reduction, privacy compliance, or
  general superiority to commercial document services.

## Training data

- Original checkpoint: 762 filtered CORD v0 receipts.
- Expanded checkpoint: 762 CORD receipts plus 416 SROIE-derived receipts.
- Inputs are human-annotated OCR text, not raw image OCR.
- CORD targets cover subtotal, tax, and total.
- SROIE targets cover total only. Unannotated subtotal and tax are never
  treated as absent.

CORD and SROIE use different label sources and distributions. Dataset hashes,
exclusions, preprocessing, and split metadata are recorded by the preparation
commands. Verify CORD, SROIE, and underlying ICDAR terms before redistributing
derived data or trained weights.

## Evaluation

| Checkpoint / task | Held-out result |
| --- | ---: |
| Original CORD three-field model | 79/91 exact records |
| Expanded CORD three-field model | 76/91 exact records |
| Expanded SROIE three-field prompt | 55/76 totals correct |
| Expanded SROIE total-only prompt | 65/76 totals correct |

The original CORD test was inspected during an earlier corrected experiment,
so it is not a pristine first-look set. The SROIE split is held out and grouped
by exact normalized company name, but grouping does not guarantee entity-level
or merchant-level independence. Pretraining overlap and near-duplicate leakage
were not exhaustively ruled out.

## Evaluation limitations

- Small public research datasets.
- Annotated OCR rather than end-to-end OCR.
- Strict output-format scoring includes format failures as errors.
- Six SROIE documents are clipped to the FLAN input limit.
- No commercial invoice, freight, handwriting, multilingual production, or
  unseen-layout guarantee.
- Latency excludes loading, OCR, scoring, and retrieval-index construction.
- No measured total cost of ownership or break-even calculation.
- Prompt and retrieval comparisons made after preliminary analysis should be
  treated as post-hoc.

## Ethical and operational considerations

Receipts may contain personal or financial information. Run the application
locally, avoid uploading sensitive documents, and keep logs and artifacts out
of source control. Require human review for corrections and for any
financial impact. Monitor errors by merchant, locale, OCR quality, and amount
format in any future deployment.
