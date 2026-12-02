"""Reproducible CORD receipt extraction experiment."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HOME", str(Path(__file__).parent / "data" / "hf-cache"))

FIELDS = ("subtotal", "tax", "total")
CATEGORIES = {
    "sub_total.subtotal_price": "subtotal",
    "sub_total.tax_price": "tax",
    "total.total_price": "total",
}
AMOUNT = re.compile(r"(?<![\w])\d+(?:[.,]\d+)*(?![\w])")
MODEL = "google/flan-t5-small"
MODEL_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
MAX_INPUT = 512
PROMPT = (
    "Extract subtotal, tax, and total amounts from the receipt. "
    "Copy numbers exactly. Output in this format: "
    "subtotal: value; tax: value; total: value. Use null when missing.\nReceipt:\n"
)
QA_PROMPT = "Receipt:\n{text}\nQuestion: What is the {field} amount? Answer with the amount or null."


def amount_from_text(text):
    matches = [
        match.group()
        for match in AMOUNT.finditer(text)
        if not text[match.end():].lstrip().startswith("%")
    ]
    return matches[-1] if matches else None


def parse_annotation(annotation):
    values = {field: set() for field in FIELDS}
    lines = []
    for line in annotation["valid_line"]:
        text = " ".join(word["text"].strip() for word in line["words"]).strip()
        if not text:
            continue
        lines.append(text)
        field = CATEGORIES.get(line["category"])
        if field:
            value = amount_from_text(text)
            if value is None:
                return None, "labeled line has no parseable amount"
            values[field].add(value)
    if not lines:
        return None, "empty OCR annotation"
    if any(len(found) > 1 for found in values.values()):
        return None, "conflicting labeled values"
    return {
        "text": "\n".join(lines),
        "target": {field: next(iter(values[field]), None) for field in FIELDS},
    }, None


def remove_split_overlaps(records):
    seen = set()
    removed = {}
    for split in ("test", "validation", "train"):
        kept = []
        split_hashes = set()
        for item in records[split]:
            digest = hashlib.sha256(item["text"].encode("utf-8")).hexdigest()
            if digest not in seen:
                kept.append(item)
                split_hashes.add(digest)
        removed[split] = len(records[split]) - len(kept)
        records[split] = kept
        seen.update(split_hashes)
    return removed


def prepare(archives, output):
    records = {"train": [], "validation": [], "test": []}
    skipped = {"train": {}, "validation": {}, "test": {}}
    seen_paths = set()
    for archive in archives:
        with zipfile.ZipFile(archive) as source:
            for name in sorted(source.namelist()):
                match = re.fullmatch(r"CORD/(train|dev|test)/json/([^/]+\.json)", name)
                if not match:
                    continue
                if name in seen_paths:
                    raise ValueError(f"Duplicate annotation path across archives: {name}")
                seen_paths.add(name)
                split = "validation" if match.group(1) == "dev" else match.group(1)
                annotation = json.loads(source.read(name))
                record, reason = parse_annotation(annotation)
                if record is None:
                    skipped[split][reason] = skipped[split].get(reason, 0) + 1
                    continue
                record["id"] = f"{split}/{match.group(2)}"
                records[split].append(record)
    counts = {split: len(items) for split, items in records.items()}
    raw_counts = {
        split: counts[split] + sum(skipped[split].values()) for split in records
    }
    if raw_counts != {"train": 800, "validation": 100, "test": 100}:
        raise ValueError(f"Incomplete CORD v0 archives: found {raw_counts}")
    overlap_removed = remove_split_overlaps(records)
    counts = {split: len(items) for split, items in records.items()}
    output.mkdir(parents=True, exist_ok=True)
    for split, items in records.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    metadata = {
        "dataset": "CORD v0",
        "source": "https://github.com/clovaai/cord",
        "raw_counts": raw_counts,
        "included_counts": counts,
        "skipped": skipped,
        "cross_split_exact_duplicates_removed": overlap_removed,
        "exact_text_duplicates_across_splits": 0,
        "archives_sha256": {str(p): sha256_file(p) for p in archives},
        "limitations": "Publisher splits; not verified to be merchant-disjoint. OCR is human-annotated.",
    }
    write_json(output / "metadata.json", metadata)
    print(json.dumps(metadata, indent=2))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_records(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def target_text(target):
    return "; ".join(f"{field}: {target[field] if target[field] is not None else 'null'}"
                     for field in FIELDS)


def rules(text):
    result = {field: None for field in FIELDS}
    for line in text.splitlines():
        lower = line.lower()
        amount = amount_from_text(line)
        if amount is None:
            continue
        if re.search(r"\b(sub[\s-]*total|subtotal|dpp)\b", lower):
            result["subtotal"] = amount
        elif re.search(r"\b(tax|pajak|pb1|pb 1|ppn)\b", lower):
            result["tax"] = amount
        elif re.search(r"\b(grand\s*total|total|amount\s*due|due)\b", lower):
            if not re.search(r"\b(qty|quantity|item|items|change|cash|discount)\b", lower):
                result["total"] = amount
    return result


def check_arithmetic(prediction):
    """Compare unambiguous integer amounts; discounts may explain a mismatch."""
    numbers = []
    for field in FIELDS:
        value = prediction[field]
        if value is None:
            return None
        compact = value.strip().replace(" ", "")
        if re.fullmatch(r"\d+", compact):
            numbers.append(int(compact))
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", compact):
            numbers.append(int(compact.replace(",", "")))
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", compact):
            numbers.append(int(compact.replace(".", "")))
        else:
            return None
    subtotal, tax, total = numbers
    return subtotal + tax == total


def parse_prediction(text):
    value = r"(null|\d+(?:[.,]\d+)*)"
    pattern = rf"subtotal:\s*{value}\s*;\s*tax:\s*{value}\s*;\s*total:\s*{value}"
    match = re.fullmatch(pattern, text.strip(), flags=re.IGNORECASE)
    if not match:
        return None
    return {
        field: None if found.lower() == "null" else found
        for field, found in zip(FIELDS, match.groups())
    }


def parse_qa_answers(answers):
    result = {}
    for field in FIELDS:
        answer = answers[field].strip()
        if answer.lower() in ("null", "none", "not present", "n/a"):
            result[field] = None
        elif re.fullmatch(r"\d+(?:[.,]\d+)*", answer):
            result[field] = answer
        else:
            return None
    return result


def comparable(value):
    if value is None:
        return None
    return value.strip().replace(" ", "")


def score(predictions):
    count = len(predictions)
    if not count:
        raise ValueError("Cannot score an empty test split")
    metrics = {"documents": count, "invalid_outputs": 0, "record_exact": 0, "fields": {}}
    for field in FIELDS:
        metrics["fields"][field] = {"correct": 0, "present": 0, "present_correct": 0}
    for row in predictions:
        prediction = row["prediction"]
        if prediction is None:
            metrics["invalid_outputs"] += 1
        all_correct = prediction is not None
        for field in FIELDS:
            expected = comparable(row["target"][field])
            actual = comparable(prediction[field]) if prediction is not None else None
            correct = prediction is not None and actual == expected
            field_metrics = metrics["fields"][field]
            field_metrics["correct"] += int(correct)
            if expected is not None:
                field_metrics["present"] += 1
                field_metrics["present_correct"] += int(correct)
            all_correct = all_correct and correct
        metrics["record_exact"] += int(all_correct)
    metrics["record_exact_rate"] = metrics["record_exact"] / count
    for field_metrics in metrics["fields"].values():
        field_metrics["accuracy"] = field_metrics["correct"] / count
        present = field_metrics["present"]
        field_metrics["present_accuracy"] = (
            field_metrics["present_correct"] / present if present else None
        )
    return metrics


def make_collator(tokenizer):
    def collate(batch):
        inputs = tokenizer(
            [item.get("prompt", PROMPT) + item["text"] for item in batch],
            padding=True, truncation=True, max_length=MAX_INPUT, return_tensors="pt",
        )
        labels = tokenizer(
            text_target=[item["output"] if "output" in item else target_text(item["target"])
                         for item in batch],
            padding=True, truncation=True, max_length=96, return_tensors="pt",
        )["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs
    return collate


def clip_text(tokenizer, text):
    encoding = tokenizer(PROMPT + text, truncation=True, max_length=MAX_INPUT,
                         return_offsets_mapping=True)
    last_end = max(end for _, end in encoding["offset_mapping"])
    return text[:max(0, last_end - len(PROMPT))]


def train(data_dir, output, epochs, batch_size, learning_rate, seed):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=MODEL_REVISION).to(device)
    train_data = load_records(data_dir / "train.jsonl")
    validation_data = load_records(data_dir / "validation.jsonl")
    generator = torch.Generator().manual_seed(seed)
    collate = make_collator(tokenizer)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate
    )
    val_loader = DataLoader(validation_data, batch_size=batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not use_bfloat16)
    best_loss = float("inf")
    selected_epoch = None
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=device.type == "cuda"):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch}, step {step}/{len(train_loader)}, loss {loss.item():.4f}", flush=True)
        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for batch in val_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                validation_loss += model(**batch).loss.item()
        validation_loss /= len(val_loader)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_loader),
            "validation_loss": validation_loss,
            "elapsed_seconds": time.perf_counter() - start,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation_loss < best_loss:
            best_loss = validation_loss
            selected_epoch = epoch
            output.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
    write_json(output / "training.json", {
        "model": MODEL, "model_revision": MODEL_REVISION, "seed": seed, "batch_size": batch_size,
        "learning_rate": learning_rate, "selected_epoch": selected_epoch,
        "selection": "lowest validation loss", "history": history,
        "total_training_seconds": time.perf_counter() - start,
        "device": str(device), "torch_version": torch.__version__,
        "precision": "bfloat16" if use_bfloat16 else ("float16" if device.type == "cuda" else "float32"),
    })
    print(f"Best checkpoint saved to {output}", flush=True)


def generate(model, tokenizer, text, device, prompt=None):
    import torch

    tokens = tokenizer(
        PROMPT + text if prompt is None else prompt,
        truncation=True, max_length=MAX_INPUT, return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        output = model.generate(**tokens, max_new_tokens=96, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def evaluate(data_dir, checkpoint, output, methods, split):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_records(data_dir / f"{split}.jsonl")
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    input_tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    for record in records:
        clipped = clip_text(input_tokenizer, record["text"])
        record["truncated"] = clipped != record["text"]
        record["text"] = clipped
    truncated = sum(record["truncated"] for record in records)
    results = {}
    output.mkdir(parents=True, exist_ok=True)
    for name in methods:
        model = tokenizer = None
        source = MODEL if name in ("base", "base_qa") else str(checkpoint)
        if name != "rules":
            options = {"revision": MODEL_REVISION} if name in ("base", "base_qa") else {}
            tokenizer = AutoTokenizer.from_pretrained(source, **options)
            model = AutoModelForSeq2SeqLM.from_pretrained(source, **options).to(device).eval()
        if name == "base_qa":
            for record in records:
                for field in FIELDS:
                    question = QA_PROMPT.format(text=record["text"], field=field)
                    if len(tokenizer(question)["input_ids"]) > MAX_INPUT:
                        raise ValueError(f"QA prompt would truncate receipt {record['id']}")
        predictions = []
        started = time.perf_counter()
        for index, record in enumerate(records, 1):
            if name == "rules":
                raw = None
                prediction = rules(record["text"])
            elif name == "base_qa":
                raw = {
                    field: generate(model, tokenizer, record["text"], device,
                                    QA_PROMPT.format(text=record["text"], field=field))
                    for field in FIELDS
                }
                prediction = parse_qa_answers(raw)
            else:
                raw = generate(model, tokenizer, record["text"], device)
                prediction = parse_prediction(raw)
            predictions.append({
                "id": record["id"], "target": record["target"],
                "prediction": prediction, "raw_output": raw,
            })
            if index % 20 == 0:
                print(f"{name}: {index}/{len(records)}", flush=True)
        elapsed = time.perf_counter() - started
        metrics = score(predictions)
        metrics.update({
            "elapsed_seconds": elapsed,
            "seconds_per_document": elapsed / len(records),
            "truncated_documents": truncated,
            "timing_note": (
                "Sequential extraction; model loading, shared input clipping, OCR, and scoring excluded. "
                "Model timing includes tokenization."
            ),
        })
        results[name] = metrics
        write_json(output / f"{name}_predictions.json", predictions)
        print(f"{name}: {json.dumps(metrics)}", flush=True)
        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    report = {
        "dataset": metadata,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "checkpoint": str(checkpoint),
        "device": str(device),
        "evaluation_split": f"publisher {split} split; not verified merchant-disjoint",
        "complete_comparison": {"rules", "base", "base_qa", "fine_tuned"}.issubset(methods),
        "results": results,
    }
    write_json(output / "comparison.json", report)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "documents", "record_exact_rate", "total_accuracy",
                         "subtotal_accuracy", "tax_accuracy", "invalid_outputs", "seconds_per_document"])
        for name, result in results.items():
            writer.writerow([name, result["documents"], result["record_exact_rate"],
                             *(result["fields"][f]["accuracy"] for f in ("total", "subtotal", "tax")),
                             result["invalid_outputs"], result["seconds_per_document"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--archives", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("data/processed"))
    p = sub.add_parser("train")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("artifacts/model"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("evaluate")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/model"))
    p.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    p.add_argument("--methods", nargs="+", choices=("rules", "base", "base_qa", "fine_tuned"),
                   default=["rules", "base", "base_qa", "fine_tuned"])
    p.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archives, args.output)
    elif args.command == "train":
        train(args.data, args.output, args.epochs, args.batch_size, args.learning_rate, args.seed)
    else:
        if len(set(args.methods)) != len(args.methods):
            parser.error("--methods cannot contain duplicates")
        evaluate(args.data, args.checkpoint, args.output, args.methods, args.split)


if __name__ == "__main__":
    main()
