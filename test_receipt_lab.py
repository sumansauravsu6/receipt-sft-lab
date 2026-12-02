from receipt_lab import (
    amount_from_text, check_arithmetic, parse_annotation, parse_prediction, parse_qa_answers,
    make_collator, remove_split_overlaps, rules, score, target_text,
)
from expanded_experiment import (
    merchant_split, paired_total_comparison, parse_total, reconstruct_ocr, retrieval_index, retrieve_examples,
    sroie_record, TOTAL_PROMPT,
)


def test_annotation_keeps_ocr_and_rejects_conflicting_labels():
    line = lambda category, text: {"category": category, "words": [{"text": text}]}
    example = {"valid_line": [line("sub_total.tax_price", "PB1 10% 1,000"),
                              line("total.total_price", "TOTAL 11,000")]}
    record, reason = parse_annotation(example)
    assert reason is None
    assert record["target"] == {"subtotal": None, "tax": "1,000", "total": "11,000"}
    example["valid_line"].append(line("total.total_price", "TOTAL 12,000"))
    assert parse_annotation(example)[0] is None


def test_rule_baseline_does_not_confuse_total_qty_with_total():
    text = "SUBTOTAL 10,000\nPB1 10% 1,000\nGRAND TOTAL 11,000\nTOTAL QTY 2"
    assert amount_from_text("TAX 10% 1,000") == "1,000"
    assert rules(text) == {"subtotal": "10,000", "tax": "1,000", "total": "11,000"}


def test_invalid_model_output_is_not_credited_for_missing_fields():
    expected = {"subtotal": None, "tax": None, "total": "11,000"}
    assert parse_prediction("total: 11,000") is None
    assert parse_prediction(target_text(expected)) == expected
    metrics = score([{"target": expected, "prediction": None}])
    assert metrics["invalid_outputs"] == 1
    assert metrics["fields"]["tax"]["correct"] == 0
    assert metrics["record_exact"] == 0


def test_overlap_removal_preserves_test_then_validation():
    records = {
        "test": [{"text": "test"}],
        "validation": [{"text": "test"}, {"text": "validation"}],
        "train": [{"text": "test"}, {"text": "validation"}, {"text": "train"}],
    }
    assert remove_split_overlaps(records) == {"test": 0, "validation": 1, "train": 2}
    assert records["test"] == [{"text": "test"}]
    assert records["validation"] == [{"text": "validation"}]
    assert records["train"] == [{"text": "train"}]


def test_arithmetic_refuses_ambiguous_decimals_and_checks_grouped_integers():
    assert check_arithmetic({"subtotal": "10,000", "tax": "1,000", "total": "11,000"}) is True
    assert check_arithmetic({"subtotal": "10,000", "tax": "1,000", "total": "10,500"}) is False
    assert check_arithmetic({"subtotal": "10.50", "tax": "1", "total": "11.50"}) is None


def test_qa_baseline_requires_an_amount_or_explicit_missing_value():
    assert parse_qa_answers({"subtotal": "none", "tax": "1,000", "total": "11,000"}) == {
        "subtotal": None, "tax": "1,000", "total": "11,000"
    }
    assert parse_qa_answers({"subtotal": "unknown text", "tax": "null", "total": "11,000"}) is None


def test_sroie_extracts_only_labeled_total_and_reconstructs_lines_without_labels():
    def item(label, text, x, y):
        return {"label": label, "text": text,
                "box": [[x, y], [x + 10, y], [x + 10, y + 10], [x, y + 10]]}
    boxes = [item("company", "ACME", 1, 0), item("total", "RM 9.00", 30, 20),
             item("other", "TOTAL", 1, 20)]
    record, reason = sroie_record(boxes, 3)
    assert reason is None
    assert record["text"] == "ACME\nTOTAL RM 9.00"
    assert record["target"] == {"total": "9.00"}
    assert "subtotal" not in TOTAL_PROMPT.lower()
    assert merchant_split(record["merchant"]) == merchant_split("acme")
    assert reconstruct_ocr([]) == ""
    boxes.append(item("total", "10.00", 40, 20))
    assert sroie_record(boxes, 3) == (None, "ambiguous total")


def test_total_parser_rejects_explanations_and_unannotated_fields():
    assert parse_total("total: 9.00") == "9.00"
    assert parse_total("total: 9.00.") == "9.00"
    assert parse_total("The total is 9.00") is None
    assert parse_total("subtotal: null; tax: null; total: 9.00") is None


def test_collator_uses_total_only_label_for_partially_annotated_receipt():
    import torch

    class Tokenizer:
        pad_token_id = 0

        def __init__(self):
            self.inputs = None
            self.targets = None

        def __call__(self, texts=None, text_target=None, **kwargs):
            if text_target is not None:
                self.targets = text_target
            else:
                self.inputs = texts
            return {"input_ids": torch.tensor([[2, 0], [3, 0]])}

    tokenizer = Tokenizer()
    cord_target = {"subtotal": None, "tax": None, "total": "10"}
    batch = [{"text": "cord", "target": cord_target},
             {"text": "sroie", "prompt": TOTAL_PROMPT, "output": "total: 9.00"}]
    collated = make_collator(tokenizer)(batch)
    assert tokenizer.targets == [target_text(cord_target), "total: 9.00"]
    assert tokenizer.inputs[1] == TOTAL_PROMPT + "sroie"
    assert collated["labels"].tolist() == [[2, -100], [3, -100]]


def test_retrieval_uses_receipt_text_not_target_amounts():
    rows = [{"id": "a", "text": "orchard apples", "target": {"total": "999"}},
            {"id": "b", "text": "garden carrots", "target": {"total": "123"}}]
    index = retrieval_index(rows)
    assert [r["id"] for r in retrieve_examples("garden carrots 999", rows, index, 1)] == ["b"]
    assert retrieve_examples("unrelated", rows, index) == []


def test_paired_comparison_counts_invalid_predictions_as_incorrect():
    rows = [{"id": "a", "merchant": "one"}, {"id": "b", "merchant": "two"}]
    target = {"total": "9.00"}
    first = [{"id": "a", "target": target, "prediction": target},
             {"id": "b", "target": target, "prediction": None}]
    second = [{"id": "a", "target": target, "prediction": None},
              {"id": "b", "target": target, "prediction": None}]
    result = paired_total_comparison(first, second, rows, samples=100, seed=42)
    assert result["first_only_correct"] == 1
    assert result["second_only_correct"] == 0
    assert result["difference"] == 0.5
