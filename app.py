import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.data import DATA_DIR, CLASSES, get_val
from src.demo import Demo
from src.corruptions import SEVERITIES

st.set_page_config(page_title="EuroSAT label-budget demo", layout="wide")


@st.cache_resource          # load models once, not on every click
def get_demo():
    return Demo()


def big(img, size):
    """Upscale a 64x64 patch for display without blurring the pixels."""
    return img.resize((size, size), Image.NEAREST)


demo = get_demo()
st.title("Reading the Planet with Few Labels")
st.caption("DINOv2 + linear probe on EuroSAT (Sentinel-2 RGB, 64×64 px, 10 m/pixel). "
           "Similar images are retrieved from the training set only.")

# ---------------- Sidebar: inputs ----------------
with st.sidebar:
    st.header("Input")
    source = st.radio("Image source", ["Random validation example", "Upload a patch"])
    if source == "Random validation example":
        val = get_val()                                   # val, never test
        if st.button("New random example") or "idx" not in st.session_state:
            st.session_state.idx = int(np.random.default_rng().integers(len(val)))
        row = val.iloc[st.session_state.idx]
        img, true_label = Image.open(DATA_DIR / row.path), row.class_name
    else:
        f = st.file_uploader("PNG or JPG patch", type=["png", "jpg", "jpeg"])
        if f is None:
            st.info("Upload an image to begin.")
            st.stop()
        img, true_label = Image.open(f), None

    budget = st.select_slider("Labels per class used to train the probe", ["10", "50", "200", "all"], value="all")
    corruption = st.selectbox("Simulated condition", ["none"] + list(SEVERITIES))
    level = st.slider("Severity", 1, 3, 2, disabled=(corruption == "none"))
    compare = st.checkbox("Compare with fine-tuned ResNet-18", value=True)

# ---------------- Prediction ----------------
out = demo.predict(img, budget=budget, corruption=None if corruption == "none" else corruption, level=level)
probs = out["probs"]
pred = CLASSES[probs.argmax()]

left, right = st.columns([1, 2])
with left:
    shown = Image.fromarray((out["image"] * 255).round().astype(np.uint8))
    label = "Model input" + ("" if corruption == "none" else f" ({corruption}, severity {level})")
    st.image(big(shown, 256), caption=label)
    if true_label:
        st.markdown(f"**True label:** {true_label}")
with right:
    st.subheader(f"Prediction: {pred}")
    st.metric("Confidence (not calibrated)", f"{probs.max():.0%}")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASSES))
    if compare:
        rn = out["resnet_probs"]
        rn_pred = CLASSES[rn.argmax()]
        flag = " — **disagrees with the probe**" if rn_pred != pred else ""
        st.markdown(f"**Fine-tuned ResNet-18:** {rn_pred} ({rn.max():.0%}){flag}")

# ---------------- Nearest neighbours ----------------
st.subheader("5 most similar training images")
for col, (p, c, s) in zip(st.columns(5), out["neighbours"]):
    col.image(big(Image.open(DATA_DIR / p), 160), caption=f"{c} · similarity {s:.2f}")

st.caption("Out of scope: images that are not ~10 m/pixel RGB satellite patches. "
           "Predictions on such inputs are not meaningful.")