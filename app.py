import json
import time
from pathlib import Path

from receipt_lab import check_arithmetic, clip_text, generate, parse_prediction, rules

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

st.set_page_config(page_title="Receipt SFT Lab", layout="wide")
st.title("Receipt SFT Lab")
st.caption("Research demo: receipt amounts only. Verify every result before use.")


@st.cache_resource
def load_model():
    checkpoint = Path("artifacts/model")
    if not (checkpoint / "config.json").exists():
        raise FileNotFoundError("Fine-tuned checkpoint missing. Run receipt_lab.py train first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device).eval()
    return model, tokenizer, device


@st.cache_resource
def load_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


tab_demo, tab_results = st.tabs(["Extract and review", "Benchmark"])
with tab_demo:
    st.info("Upload a receipt image for local OCR, or paste OCR text. No document is sent to a model API.")
    uploaded = st.file_uploader("Receipt image", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        st.image(image, caption="Uploaded receipt", width=350)
        if st.button("Read image with OCR"):
            with st.spinner("Running local OCR..."):
                result, _ = load_ocr()(np.array(image)[:, :, ::-1].copy())
            if not result:
                st.error("OCR found no text. Try a clearer image or paste text below.")
            else:
                st.session_state["receipt_text"] = "\n".join(line[1] for line in result)
    text = st.text_area("OCR text", key="receipt_text", height=250,
                        placeholder="Paste receipt OCR text, or use the image OCR button.")
    if st.button("Extract amounts", type="primary"):
        if not text.strip():
            st.error("Provide OCR text first.")
        else:
            with st.spinner("Running extraction..."):
                model, tokenizer, device = load_model()
                clipped = clip_text(tokenizer, text)
                started = time.perf_counter()
                raw = generate(model, tokenizer, clipped, device)
                prediction = parse_prediction(raw)
                elapsed = time.perf_counter() - started
                st.session_state["extraction"] = (
                    rules(clipped), prediction, raw, elapsed, clipped != text, text
                )
    if "extraction" in st.session_state and st.session_state["extraction"][-1] != text:
        del st.session_state["extraction"]
        st.warning("The OCR text changed. Run extraction again.")
    if "extraction" in st.session_state:
        baseline, prediction, raw, elapsed, was_truncated, _ = st.session_state["extraction"]
        if was_truncated:
            st.warning("The input exceeded the model limit; both methods used only the beginning of the text.")
        left, right = st.columns(2)
        left.subheader("Rule baseline")
        left.json(baseline)
        right.subheader("Fine-tuned model")
        if prediction is None:
            right.error("The model did not return the required three-field format. Review the raw output.")
            right.code(raw)
        else:
            right.json(prediction)
            right.caption(f"Local model inference: {elapsed:.2f} seconds")
            arithmetic = check_arithmetic(prediction)
            if arithmetic is False:
                st.warning("Subtotal plus tax differs from total. Discounts or other charges may explain this; review the receipt.")
            elif arithmetic is True:
                st.success("Subtotal plus tax matches total for the extracted integer amounts.")
            else:
                st.info("Arithmetic check unavailable: one or more values are missing or ambiguous.")
            st.subheader("Review and correct")
            with st.form("review"):
                corrected = {
                    field: st.text_input(field.capitalize(), value=prediction[field] or "")
                    for field in ("subtotal", "tax", "total")
                }
                submitted = st.form_submit_button("Prepare reviewed JSON")
            if submitted:
                reviewed = {field: value.strip() or None for field, value in corrected.items()}
                st.download_button("Download reviewed JSON", json.dumps(reviewed, indent=2),
                                   file_name="reviewed-receipt.json", mime="application/json")

with tab_results:
    path = Path("artifacts/evaluation/comparison.json")
    if not path.exists():
        st.warning("Benchmark results not found. Run receipt_lab.py evaluate first.")
    else:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report.get("complete_comparison"):
            st.warning("Partial benchmark only: not all four methods have been evaluated.")
        st.write("Official CORD test split, using annotated OCR, not the image OCR above.")
        st.caption("Publisher splits are not verified merchant-disjoint. Accuracy is not production performance.")
        st.caption("Field accuracy includes missing annotations; present-only accuracy is in the JSON report.")
        st.caption("The format fix and question-answering baseline were made after an initial test run.")
        st.table([
            {
                "Method": name,
                "Exact record": f"{metrics['record_exact_rate']:.1%}",
                "Total field": f"{metrics['fields']['total']['accuracy']:.1%}",
                "Subtotal field": f"{metrics['fields']['subtotal']['accuracy']:.1%}",
                "Tax field": f"{metrics['fields']['tax']['accuracy']:.1%}",
                "Invalid outputs": metrics["invalid_outputs"],
                "Milliseconds/document": f"{metrics['seconds_per_document'] * 1000:.3f}",
            }
            for name, metrics in report["results"].items()
        ])
