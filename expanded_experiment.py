"""Prepare and evaluate the CORD plus SROIE experiment."""

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

from receipt_lab import (
    FIELDS, MODEL, MODEL_REVISION, PROMPT, amount_from_text, clip_text, comparable,
    generate, load_records, parse_prediction, rules, score, sha256_file, target_text, write_json,
)

TOTAL_PROMPT = (
    "Extract the total amount from the receipt. Copy the number exactly. "
    "Output in this format: total: value.\nReceipt:\n"
)
DATA_SHA256 = "6f88c537f3eaac955e2d1c59d3c269a9e83a30836c92efcd82b0e9d467f814cf"


def reconstruct_ocr(boxes):
    words = []
    for box in boxes:
        text = box["text"].strip()
        if not text:
            continue
        points = box["box"]
        xs, ys = zip(*points)
        words.append((sum(ys) / len(ys), min(xs), max(ys) - min(ys), text))
    lines = []
    for y, x, height, text in sorted(words):
        if lines and abs(y - lines[-1]["y"]) <= max(3, min(height, lines[-1]["height"]) * 0.5):
            line = lines[-1]
            line["words"].append((x, text))
        else:
            lines.append({"y": y, "height": height, "words": [(x, text)]})
    return "\n".join(" ".join(text for _, text in sorted(line["words"])) for line in lines)


def normalize_text(text):
    return " ".join(text.casefold().split())


def sroie_record(boxes, row_id):
    company = " ".join(b["text"].strip() for b in boxes if b["label"] == "company")
    merchant = re.sub(r"[^a-z0-9]+", "", company.casefold())
    totals = [b["text"].strip() for b in boxes if b["label"] == "total"]
    if not merchant:
        return None, "missing merchant"
    if len(totals) != 1:
        return None, "ambiguous total"
    total = amount_from_text(totals[0])
    if total is None:
        return None, "unparseable total"
    text = reconstruct_ocr(boxes)
    if not text:
        return None, "empty OCR"
    return {"id": f"sroie/{row_id}", "merchant": merchant, "text": text,
            "target": {"total": total}}, None


def merchant_split(merchant):
    bucket = int(hashlib.sha256(merchant.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "test" if bucket < 2 else "validation" if bucket < 4 else "train"


def prepare(source, cord, output):
    import pyarrow.parquet as pq

    digest = sha256_file(source)
    if digest != DATA_SHA256:
        raise ValueError(f"Unexpected SROIE source hash: {digest}")
    cord_records = {s: load_records(cord / f"{s}.jsonl") for s in ("train", "validation", "test")}
    seen = {normalize_text(row["text"]) for rows in cord_records.values() for row in rows}
    splits = {s: [] for s in ("train", "validation", "test")}
    excluded = Counter()
    rows = pq.read_table(source, columns=["ocr"]).to_pylist()
    for index, row in enumerate(rows):
        record, reason = sroie_record(row["ocr"], index)
        if reason:
            excluded[reason] += 1
            continue
        normalized = normalize_text(record["text"])
        if normalized in seen:
            excluded["exact normalized text duplicate"] += 1
            continue
        seen.add(normalized)
        splits[merchant_split(record["merchant"])].append(record)
    output.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        if not records:
            raise ValueError(f"Empty SROIE {split} split")
        with (output / f"sroie-{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    mixed_train = cord_records["train"] + [
        {"id": r["id"], "text": r["text"], "prompt": TOTAL_PROMPT,
         "output": f"total: {r['target']['total']}"}
        for r in splits["train"]
    ]
    for name, records in (("train", mixed_train), ("validation", cord_records["validation"])):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    metadata = {
        "source": "https://huggingface.co/datasets/arvindrajan92/sroie_document_understanding",
        "revision": "3e9c4eb6eb75d1a72396ab005bcd0abdcf319060",
        "sha256": digest, "source_rows": len(rows), "excluded": dict(excluded),
        "sroie_split_counts": {s: len(v) for s, v in splits.items()},
        "merchant_counts": {s: len({r["merchant"] for r in v}) for s, v in splits.items()},
        "cord_training_count": len(cord_records["train"]),
        "mixed_training_count": len(mixed_train),
        "selection": "CORD validation loss only",
        "split": "sha256 of normalized annotated company name; exact-name group disjoint, not proven entity disjoint",
        "limitations": "SROIE subtotal and tax are unannotated, not negative labels. OCR is annotated.",
    }
    write_json(output / "metadata.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)


def parse_total(raw):
    match = re.fullmatch(r"total:\s*(\d+(?:[.,]\d+)*)\s*\.?", raw.strip(), re.IGNORECASE)
    return match.group(1) if match else None


def retrieval_index(records):
    documents = [Counter(re.findall(r"[a-z0-9]+", row["text"].casefold())) for row in records]
    frequencies = Counter(term for doc in documents for term in doc)
    weights = {term: math.log((len(documents) + 1) / (count + 1)) + 1
               for term, count in frequencies.items()}
    vectors = [{term: (1 + math.log(count)) * weights[term] for term, count in doc.items()}
               for doc in documents]
    norms = [math.sqrt(sum(weight * weight for weight in vector.values())) for vector in vectors]
    return vectors, norms, weights


def retrieve_examples(text, records, index, limit=2):
    vectors, norms, weights = index
    counts = Counter(re.findall(r"[a-z0-9]+", text.casefold()))
    query = {term: (1 + math.log(count)) * weights[term] for term, count in counts.items()
             if term in weights}
    query_norm = math.sqrt(sum(weight * weight for weight in query.values()))
    if not query_norm:
        return []
    similarities = [
        sum(weight * vector.get(term, 0) for term, weight in query.items()) / (query_norm * norm)
        if norm else 0 for vector, norm in zip(vectors, norms)
    ]
    ranked = sorted(range(len(records)), key=lambda i: (-similarities[i], records[i]["id"]))
    return [records[i] for i in ranked[:limit] if similarities[i] > 0]


def paired_total_comparison(first, second, records, samples=10000, seed=42):
    a = {row["id"]: row for row in first}
    b = {row["id"]: row for row in second}
    groups = {row["id"]: row["merchant"] for row in records}
    if not groups or a.keys() != b.keys() or a.keys() != groups.keys():
        raise ValueError("Prediction IDs must exactly match the SROIE evaluation split")
    if samples < 1:
        raise ValueError("samples must be positive")
    differences = {}
    first_only = second_only = 0
    def correct(row):
        prediction = row["prediction"]
        return prediction is not None and comparable(prediction["total"]) == comparable(row["target"]["total"])

    for key in groups:
        if a[key]["target"] != b[key]["target"]:
            raise ValueError(f"Different targets for {key}")
        one, two = correct(a[key]), correct(b[key])
        first_only += int(one and not two)
        second_only += int(two and not one)
        differences.setdefault(groups[key], []).append(int(one) - int(two))
    clusters = list(differences.values())
    rng = random.Random(seed)
    bootstraps = []
    for _ in range(samples):
        chosen = [rng.choice(clusters) for _ in clusters]
        bootstraps.append(sum(sum(group) for group in chosen) / sum(len(group) for group in chosen))
    bootstraps.sort()
    return {
        "documents": len(groups), "merchant_groups": len(clusters),
        "first_only_correct": first_only, "second_only_correct": second_only,
        "difference": (first_only - second_only) / len(groups),
        "cluster_bootstrap_95_percentile": [bootstraps[int(samples * 0.025)],
                                           bootstraps[min(samples - 1, int(samples * 0.975))]],
        "samples": samples, "seed": seed,
    }


def run_evaluation(records, dataset, method, checkpoint, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    common_tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    inputs = []
    for record in records:
        clipped = clip_text(common_tokenizer, record["text"])
        inputs.append((record, clipped, clipped != record["text"]))
    model = tokenizer = None
    total_mode = method.endswith("_total")
    if method.startswith("qwen"):
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(checkpoint), local_files_only=True, dtype=torch.float16 if device.type == "cuda" else torch.float32
        ).to(device).eval()
    elif method != "rules":
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(str(checkpoint), local_files_only=True).to(device).eval()
    retrieval_records = []
    retrieval_index_data = None
    if method == "qwen_rag":
        source = Path(r"data\processed\train.jsonl") if dataset == "cord" else Path(r"data\expanded\sroie-train.jsonl")
        retrieval_records = load_records(source)
        retrieval_index_data = retrieval_index(retrieval_records)
    rows = []
    started = time.perf_counter()
    for index, (record, text, truncated) in enumerate(inputs, 1):
        retrieved = []
        if method == "rules":
            raw, prediction = None, rules(text)
        elif method.startswith("qwen"):
            instruction = TOTAL_PROMPT if dataset == "sroie" else PROMPT
            prompt = instruction + text
            if method == "qwen_rag":
                examples = retrieve_examples(text, retrieval_records, retrieval_index_data)
                retrieved = [example["id"] for example in examples]
                demonstrations = []
                for example in examples:
                    answer = (f"total: {example['target']['total']}" if dataset == "sroie"
                              else target_text(example["target"]))
                    demonstrations.append(instruction + clip_text(common_tokenizer, example["text"]) +
                                          "\nAnswer: " + answer)
                prompt = ("Use the following examples only as formatting and extraction examples; "
                          "do not copy amounts unless they occur in the final receipt.\n\n" +
                          "\n\n".join(demonstrations) + "\n\nNow extract this receipt:\n" + prompt)
            messages = [{"role": "user", "content": prompt}]
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     return_tensors="pt").to(device)
            with torch.inference_mode():
                result = model.generate(encoded, attention_mask=torch.ones_like(encoded),
                                        max_new_tokens=80, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(result[0, encoded.shape[-1]:], skip_special_tokens=True)
            if dataset == "sroie":
                value = parse_total(raw)
                prediction = {"total": value} if value is not None else None
            else:
                prediction = parse_prediction(raw)
        elif total_mode:
            raw = generate(model, tokenizer, text, device, TOTAL_PROMPT + text)
            value = parse_total(raw)
            prediction = {"total": value} if value is not None else None
        else:
            raw = generate(model, tokenizer, text, device)
            prediction = parse_prediction(raw)
        rows.append({"id": record["id"], "target": record["target"], "prediction": prediction,
                     "raw_output": raw, "truncated": truncated, "retrieved_ids": retrieved})
        if index % 20 == 0:
            print(f"{dataset} {method}: {index}/{len(inputs)}", flush=True)
    elapsed = time.perf_counter() - started
    if dataset == "cord":
        metrics = score(rows)
    else:
        correct = sum(row["prediction"] is not None and
                      comparable(row["prediction"]["total"]) == comparable(row["target"]["total"])
                      for row in rows)
        metrics = {"documents": len(rows), "total_correct": correct, "total_accuracy": correct / len(rows),
                   "invalid_outputs": sum(row["prediction"] is None for row in rows)}
    metrics.update({"elapsed_seconds": elapsed, "seconds_per_document": elapsed / len(rows),
                    "truncated_documents": sum(r["truncated"] for r in rows),
                    "device": "cpu" if method == "rules" else str(device),
                    "checkpoint": None if method == "rules" else str(checkpoint),
                    "note": "Time excludes loading, clipping, OCR and scoring; generation is sequential."})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{dataset}-{method}-predictions.json", rows)
    write_json(output / f"{dataset}-{method}-metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=Path(r"data\downloads\sroie-enriched.parquet"))
    prep.add_argument("--cord", type=Path, default=Path(r"data\processed"))
    prep.add_argument("--output", type=Path, default=Path(r"data\expanded"))
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--dataset", choices=("cord", "sroie"), required=True)
    evaluate.add_argument("--method", choices=("rules", "old", "new", "old_total", "new_total", "qwen", "qwen_rag"), required=True)
    evaluate.add_argument("--checkpoint", type=Path, default=Path(r"artifacts\model"))
    evaluate.add_argument("--output", type=Path, default=Path(r"artifacts\expanded-evaluation"))
    compare = sub.add_parser("compare-sroie")
    compare.add_argument("--first", required=True)
    compare.add_argument("--second", required=True)
    compare.add_argument("--output", type=Path, default=Path(r"artifacts\expanded-evaluation"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.cord, args.output)
    elif args.command == "evaluate":
        if args.dataset == "cord" and args.method.endswith("_total"):
            parser.error("total-only methods are not comparable on all CORD fields")
        source = Path(r"data\processed\test.jsonl") if args.dataset == "cord" else Path(r"data\expanded\sroie-test.jsonl")
        run_evaluation(load_records(source), args.dataset, args.method, args.checkpoint, args.output)
    else:
        def predictions(name):
            return json.loads((args.output / f"sroie-{name}-predictions.json").read_text(encoding="utf-8"))
        result = paired_total_comparison(predictions(args.first), predictions(args.second),
                                         load_records(Path(r"data\expanded\sroie-test.jsonl")))
        result.update({"first": args.first, "second": args.second})
        write_json(args.output / f"sroie-paired-{args.first}-vs-{args.second}.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
