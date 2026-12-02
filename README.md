# Receipt SFT Lab

[![Tests](https://github.com/sumansauravsu6/receipt-sft-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/sumansauravsu6/receipt-sft-lab/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)

### Can a small fine-tuned model beat rules and prompting at receipt extraction?

Receipt SFT Lab is a **local, evidence-first machine learning project** that
explores that question. It fine-tunes FLAN-T5 to extract receipt amounts, then
compares it with deterministic rules, prompted models, and retrieval-assisted
examples. The goal is not just to train a model, but to understand when
fine-tuning helps, when it does not, and what the results actually support.

> **Research prototype, not a production financial system.** Scores below use
> annotated OCR, not end-to-end image OCR. The test sets are small; costs and
> commercial accuracy have not been established.

![Receipt SFT Lab Streamlit demo](docs/assets/receipt-sft-lab-demo.png)

## Results at a glance

| Method | SROIE total accuracy | CORD exact record |
| --- | ---: | ---: |
| Rules | 40/76 (52.6%) | 65/91 (71.4%) |
| Original fine-tuned FLAN | 30/76 (39.5%)* | **79/91 (86.8%)** |
| Expanded fine-tuned FLAN | **65/76 (85.5%)*** | 76/91 (83.5%) |
| Qwen2.5-0.5B-Instruct | 56/76 (73.7%) | 9/91 (9.9%) |
| Qwen + retrieved examples | 48/76 (63.2%) | 33/91 (36.3%) |

\* SROIE uses a total-only prompt: the expanded model was trained on that task,
whereas the original model was not. Both checkpoints with the same three-field
prompt scored 55/76 and 27/76 respectively. SROIE totals and CORD three-field
record matches are different metrics and should not be compared across columns.

**The takeaway:** more diverse training data improved this SROIE test but
slightly reduced CORD performance. Retrieval helped Qwen on CORD, but not on
SROIE. This is evidence about these specific experiments, not proof that SFT
always wins or that retrieval cannot help. The SROIE comparison against Qwen
has a wide confidence interval that includes zero; see the details below.

## What this project demonstrates

- **Fine-tuning and evaluation:** two trained checkpoints, validation-based
  model selection, reproducible data preparation, and per-receipt predictions.
- **Meaningful baselines:** rules, prompted FLAN, Qwen, and a post-hoc
  retrieval-assisted Qwen baseline using two training examples.
- **Data-aware engineering:** SROIE's unannotated subtotal and tax are not
  treated as missing labels; exact-name merchant groups are kept in separate
  SROIE splits.
- **Interactive demo:** local image OCR, editable extraction results, JSON
  export, and a benchmark dashboard. The demo uses the **original** checkpoint,
  not the expanded checkpoint.
- **Honest analysis:** invalid outputs, leakage limitations, uncertainty,
  training time, and the absence of a demonstrated cost saving are reported.

```text
Receipt image -> local OCR -> amount extraction -> review -> JSON export
Annotated OCR -> rules / prompted models / fine-tuned models -> evaluation
```

Start with [Windows setup](#windows-setup), then see the
[expanded experiment](#expanded-data-experiment) for training and evaluation
details. Data and model artifacts are ignored by Git; obtain datasets and train
the checkpoints locally as described below. Verify upstream SROIE rights before
redistributing derived datasets or weights. See the
[model card](MODEL_CARD.md) for intended use, limitations, and evaluation
details.

## Measured results

On 2 December 2026, the corrected experiment used 762 training, 94 validation,
and 91 test receipts after the exclusions described below.

| Method | Exact records | Invalid outputs |
| --- | ---: | ---: |
| Rules | 65/91 (71.4%) | 0 |
| FLAN-T5 base, structured prompt | 0/91 (0.0%) | 91 |
| FLAN-T5 base, three questions | 3/91 (3.3%) | 41 |
| Fine-tuned FLAN-T5 | 79/91 (86.8%) | 0 |

The fine-tuned model exceeded this rules baseline by 15.4 percentage points in
record exact match, but rules were substantially faster. Base-model failures
include output-format failures and should not be read as a general measure of
its ability to find amounts. For field scores, a record with an invalid output
receives no credit for any field. These are small-sample research results,
not evidence of savings or production accuracy.

The corrected run trained for 249 seconds on an NVIDIA RTX 2000 Ada laptop GPU,
with five epochs and the fourth selected by validation loss. The measured
sequential extraction time was about 0.64 seconds per receipt for the
fine-tuned model, excluding OCR and model loading; it is not a production
latency benchmark. Compute cost and labeling cost were not measured.

Possible resume wording (include the caveat in a project description):

> Fine-tuned FLAN-T5 for receipt amount extraction and benchmarked against rules
> and prompted baselines; achieved 79/91 exact matches versus 65/91 for rules
> on a filtered CORD test split using annotated OCR.

## What the experiment measures

- Dataset: [CORD v0](https://github.com/clovaai/cord), 1,000 annotated Indonesian
  receipts. The publisher's train/dev/test split is used. It is not verified to
  be merchant-disjoint.
- Inputs: the dataset's human-annotated OCR text, not OCR generated by the demo.
  Categories are excluded from inputs; they are used only to derive targets.
- Targets: amount strings on `sub_total.subtotal_price`,
  `sub_total.tax_price`, and `total.total_price` lines. A missing annotation
  becomes `null`; this does not prove that the field is absent from the image.
  Documents with conflicting values or unparseable labeled amounts are excluded
  and counted. This is a narrow, automatically derived benchmark, not a fully
  human-verified invoice benchmark.
- Leakage protection: exact identical OCR text across splits is removed from
  training or validation, prioritizing the test split, then validation. This
  does **not** prevent near duplicates or guarantee unseen merchants/layouts.
- All methods receive the same input truncated to the base model's 512-token
  limit. The structured base and fine-tuned models use the same prompt and
  greedy decoding. They output a
  three-field text format, parsed into JSON, because this model's tokenizer
  cannot represent JSON braces. A separate base-model question-answering
  baseline uses three prompts per document and is parsed strictly. The fine-tuned
  checkpoint is selected by validation loss without tuning on test.
- Record exact match requires all three values to match, including `null`.
  Field accuracy includes missing labels; present-only accuracy, invalid model
  outputs, truncated documents and sequential timing are also recorded. Amount
  comparison ignores surrounding/internal spaces but otherwise requires exact
  characters; punctuation and decimal variants are not normalized.

An initial run used JSON-brace targets, producing invalid outputs because braces
became unknown tokens. This format issue was discovered during test evaluation;
the corrected experiment reruns the same split, so it is not a pristine
first-look test. Initial artifacts are kept separately when available.
The three-question baseline was added after the structured base model failed
to follow the requested output format, and is therefore also a post-hoc
comparison rather than a pre-registered test.

The OCR used in the app is not evaluated by these numbers. No commercial
invoice, freight, unseen-merchant, production reliability, or cost-savings
claim follows from this experiment. External retrieval is not required by the
task definition, but retrieved examples may still help a model.

## Expanded data experiment

The expanded checkpoint was trained **from the same base model**, not from the
old fine-tuned checkpoint: 762 CORD examples plus 416 SROIE-derived examples,
five epochs, batch size 4, learning rate 5e-5, seed 42. The fourth epoch was
selected by CORD validation loss; training took about 373 seconds on the same
GPU. This changes the training mixture, number of optimizer updates, and task
instructions, so it is not an isolated causal test of dataset size alone.
The original model and demo remain unchanged.

The SROIE source has 652 receipts. We excluded 28 normalized exact OCR
duplicates and two ambiguous totals, then split the rest by a deterministic
hash of normalized company labels: 416 train, 130 validation and 76 test,
with 142, 40 and 50 exact-name groups respectively. Exact-name groups and exact
reconstructed OCR do not cross splits; different names can still refer to the
same merchant, and near duplicates and pretraining overlap were not ruled out.
The SROIE test was not used for training or checkpoint selection.
The CORD test was already inspected in prior experiments.

Only the SROIE **total** is annotated for this task. Its training examples have
a separate total-only prompt and target; they do not label unannotated tax or
subtotal as absent. Inputs use reconstructed annotated OCR boxes without their
field labels. All methods use the same receipt text clipped to the FLAN
512-token three-field prompt; six SROIE test receipts were clipped.
Strict scoring counts a malformed response as wrong and compares the amount
string exactly apart from whitespace. This includes formatting failures, and
the benchmark is not an image-OCR accuracy measure.

| SROIE holdout method | Correct total | Invalid outputs |
| --- | ---: | ---: |
| Rules | 40/76 (52.6%) | 0 |
| Original fine-tuned FLAN, three-field prompt | 27/76 (35.5%) | 34 |
| Expanded fine-tuned FLAN, three-field prompt | 55/76 (72.4%) | 6 |
| Original fine-tuned FLAN, total-only prompt | 30/76 (39.5%) | 22 |
| Expanded fine-tuned FLAN, total-only prompt | 65/76 (85.5%) | 1 |
| Qwen2.5-0.5B-Instruct, total-only prompt | 56/76 (73.7%) | 2 |
| Qwen plus two retrieved examples, total-only | 48/76 (63.2%) | 0 |

The total-only prompt is part of the expanded model's training task, but was
not part of the old model's training. The three-field rows provide a matched
prompt comparison; the total-only rows compare the same task-specific prompt
but not the same training instructions. This is a small, geographically and
source-specific holdout, not a population-wide accuracy claim.

On the reused CORD test, the original checkpoint scored 79/91 (86.8%) exact
records, versus 76/91 (83.5%) for the expanded checkpoint and 65/91 (71.4%)
for rules. Qwen scored 9/91 (9.9%; 55 malformed responses), while Qwen with
retrieved examples scored 33/91 (36.3%; 9 malformed responses). Retrieval
helped this particular Qwen setup on CORD but not SROIE. The expanded model
therefore improves the SROIE comparison but does not improve every benchmark.
Keep the original demo model unless the target workload and validation results
support changing it.

Qwen is a larger, separately pretrained instruction model with greedy
decoding. The retrieval-assisted baseline uses TF-IDF cosine similarity over
training receipt text to retrieve at most two labeled training examples,
which are included as few-shot demonstrations; it is not a full external
knowledge-base RAG system. It was added after observing preliminary test
results and should be treated as post-hoc. One prompt/retriever configuration
is not proof that RAG cannot help. SROIE Qwen and expanded FLAN share the
total-only instruction and clipped receipt text, although the retrieval
variant additionally receives demonstrations. On this run the expanded
total-only FLAN took about 0.23 s/receipt, Qwen 0.83 s, and Qwen with
retrieval 0.94 s; these sequential local measurements exclude model loading,
input clipping, OCR, scoring and index construction, and are not a production
latency or cost benchmark.

For the SROIE total-only comparison against Qwen, 15 receipts were correct only
for expanded FLAN and six only for Qwen. The observed paired difference is
11.8 percentage points; a 10,000-resample, seed-42 percentile bootstrap by
exact-name merchant group gives an approximate 95% interval of -3.6 to +23.1
points. This exploratory interval includes zero, and entity-name grouping is
imperfect. It does not establish a general superiority over Qwen or other
models. Against rules the observed difference is +32.9 points, with an
approximate group-bootstrap interval of +6.3 to +54.9 points. These intervals
do not account for prompt selection or multiple comparisons.

To reproduce the expanded experiment, download the pinned
[SROIE parquet](https://huggingface.co/datasets/arvindrajan92/sroie_document_understanding/resolve/3e9c4eb6eb75d1a72396ab005bcd0abdcf319060/data/train-00000-of-00001-66201d4afd6b73ca.parquet)
to `data\downloads\sroie-enriched.parquet`; preparation checks its SHA-256.
Then run:

```powershell
.\.venv\Scripts\python.exe expanded_experiment.py prepare
.\.venv\Scripts\python.exe receipt_lab.py train --data data\expanded --output artifacts\model-expanded --epochs 5 --batch-size 4 --learning-rate 0.00005 --seed 42
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method rules
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method old --checkpoint artifacts\model
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method new --checkpoint artifacts\model-expanded
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method old_total --checkpoint artifacts\model
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method new_total --checkpoint artifacts\model-expanded
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset cord --method new --checkpoint artifacts\model-expanded
```

For Qwen, download these files from the pinned revision into
`data\models\qwen2.5-0.5b-instruct`. The weights' SHA-256 must be
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.

```powershell
$dir = 'data\models\qwen2.5-0.5b-instruct'
New-Item -ItemType Directory -Force $dir | Out-Null
$base = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775'
foreach ($file in @('config.json','generation_config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt','model.safetensors')) {
    curl.exe --fail --location --output (Join-Path $dir $file) "$base/$file"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $file" }
}
if ((Get-FileHash (Join-Path $dir 'model.safetensors') -Algorithm SHA256).Hash -ne 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe') { throw 'Qwen weights hash mismatch' }
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method qwen --checkpoint $dir
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset sroie --method qwen_rag --checkpoint $dir
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset cord --method qwen --checkpoint $dir
.\.venv\Scripts\python.exe expanded_experiment.py evaluate --dataset cord --method qwen_rag --checkpoint $dir
.\.venv\Scripts\python.exe expanded_experiment.py compare-sroie --first new_total --second qwen
.\.venv\Scripts\python.exe expanded_experiment.py compare-sroie --first new_total --second rules
```

The expanded data metadata, training history, per-method metrics, raw outputs,
and per-document predictions are stored under `data\expanded`,
`artifacts\model-expanded`, and `artifacts\expanded-evaluation`. For fully
cached runs, set `$env:HF_HUB_OFFLINE='1'`; this avoids an unnecessary online
metadata lookup when the pinned base model is already cached.

## Market and research context

- [Microsoft Document Intelligence receipt model](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/prebuilt/receipt)
  offers OCR and structured receipt fields including tax and total. It is an
  end-to-end commercial alternative, not evaluated here.
- [Amazon Textract AnalyzeExpense](https://docs.aws.amazon.com/textract/latest/dg/invoices-receipts.html)
  extracts normalized receipt and invoice fields including totals, tax, and
  line items. It is also not benchmarked here.
- [Google Document AI custom extractor](https://cloud.google.com/document-ai/docs/processors-list)
  supports custom field extraction and fine-tuning; its capabilities and
  restrictions vary by processor and region. Not evaluated here.
- [Donut](https://arxiv.org/abs/2111.15664) is an OCR-free document model.
  Published image-based scores are not comparable to this post-OCR text task.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
  is a 0.49-billion-parameter instruction model and a relevant local baseline;
  it is considerably larger than FLAN-T5 small.
- [CORD](https://github.com/clovaai/cord) reports a larger research collection,
  but its public sample is 1,000 receipts, not 11,000 public training examples.
  [SROIE enriched](https://huggingface.co/datasets/arvindrajan92/sroie_document_understanding)
  provides 652 source receipts and a total label; this project uses the
  OCR annotations, not the images. The uploader declares MIT; independently
  verify the [underlying ICDAR SROIE terms](https://rrc.cvc.uab.es/?ch=13)
  before redistribution or commercial use.
- [ReceiptQA](https://huggingface.co/datasets/mahmoud2019/ReceiptQA)
  is a potential larger image question-answering dataset, but would need an
  OCR pipeline and careful label mapping before a fair comparison. Another
  supermarket receipts collection contains apparent CORD examples and was
  not assumed to be independent.

RAG can provide changing merchant policies, product knowledge, or retrieved
examples; those uses may complement extraction. It is not a substitute for
testing whether a parser reliably copies amounts from the current receipt.
No experiment here establishes that retrieval cannot help. In particular,
receipt-specific examples or external rules might improve a prompted model.

The economic decision requires an end-to-end benchmark: for volume `N`, compare
the difference in per-document inference, OCR and human-review costs against
one-time labeling/training/evaluation plus ongoing monitoring and retraining.
For a positive per-document saving `s`, a simplified break-even is
`N = upfront_cost / s`; if `s <= 0`, there is no break-even under those
assumptions. Prices, review rates, and operating costs have not been measured
here, so no saving or break-even claim is justified.

## Windows setup

Python 3.11 is recommended. Run commands from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first command installs the NVIDIA CUDA build of PyTorch; use a compatible
driver and GPU, or install a CPU build instead. The full model is fine-tuned; no
paid API or cloud service is required. Model and package downloads require
internet access and several gigabytes of free disk space.

Download both archives from the **original CORD v0 release** linked in the
[dataset README](https://github.com/clovaai/cord#download-link), and place them
in `data\downloads` as `CORD-1k-001.zip` and `CORD-1k-002.zip`. The base model
is downloaded on first use; the fine-tuned demo checkpoint must be trained
locally before launching the app.

```powershell
.\.venv\Scripts\python.exe receipt_lab.py prepare --archives data\downloads\CORD-1k-001.zip data\downloads\CORD-1k-002.zip
.\.venv\Scripts\python.exe receipt_lab.py train
.\.venv\Scripts\python.exe receipt_lab.py evaluate
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

`data\processed\metadata.json` records exclusions, overlap removal, and archive
hashes. `artifacts\model\training.json` records hyperparameters and training
history; `artifacts\evaluation\comparison.json`, `comparison.csv` and per-method
prediction files record actual test results. The model revision is pinned in
`receipt_lab.py`. Results may vary with hardware and numerical precision.
Use `evaluate --methods rules` for a rules-only partial benchmark; the report
explicitly marks it as incomplete. A full evaluation replaces that report.

## Licenses and attribution

CORD is made available under [CC BY 4.0](https://github.com/clovaai/cord);
credit Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*,
NeurIPS Document Intelligence Workshop, 2019. The base
[FLAN-T5 small model](https://huggingface.co/google/flan-t5-small) is Apache 2.0.
Review the individual dependency and OCR model licenses before redistribution.
