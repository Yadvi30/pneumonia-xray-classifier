"""
Pneumonia X-Ray Classifier — Streamlit App
Features: Upload X-ray → Prediction + Grad-CAM heatmap overlay

Run:
    pip install streamlit tensorflow scikit-learn matplotlib
    streamlit run app.py
"""

import json, random
import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import io

import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image

# ───────────────────────────────────────────────────────────
# PAGE CONFIG
# ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pneumonia X-Ray Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────────────────────────────────────
# CUSTOM CSS
# ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Mono:wght@400;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0a0d14;
    }

    section[data-testid="stSidebar"] {
        background: #111520;
        border-right: 1px solid #1e2535;
    }

    .hero {
        background: linear-gradient(135deg, #0d1b2a 0%, #112240 50%, #0d1b2a 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 2.5rem 3rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -60px; right: -60px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(0,180,255,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero h1 {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        color: #e8f4fd;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: #7a9bbf;
        font-size: 1rem;
        margin: 0;
        line-height: 1.6;
    }
    .hero .badge {
        display: inline-block;
        background: rgba(0,180,255,0.12);
        border: 1px solid rgba(0,180,255,0.3);
        color: #00b4ff;
        font-size: 0.72rem;
        font-family: 'Space Mono', monospace;
        padding: 3px 10px;
        border-radius: 20px;
        margin-bottom: 1rem;
        letter-spacing: 1px;
    }

    .result-card {
        border-radius: 14px;
        padding: 1.8rem 2rem;
        margin: 1rem 0;
        border: 1px solid;
        text-align: center;
    }
    .result-pneumonia {
        background: linear-gradient(135deg, #1f0a0a, #2d0f0f);
        border-color: #7f1d1d;
    }
    .result-normal {
        background: linear-gradient(135deg, #071a0f, #0d2818);
        border-color: #14532d;
    }
    .result-label {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .result-pneumonia .result-label { color: #f87171; }
    .result-normal    .result-label { color: #4ade80; }

    .result-sub {
        font-size: 0.9rem;
        color: #9ca3af;
        margin: 0.2rem 0;
    }

    .metric-box {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-val {
        font-family: 'Space Mono', monospace;
        font-size: 1.6rem;
        font-weight: 700;
        color: #e5e7eb;
    }
    .metric-lbl {
        font-size: 0.75rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    .section-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
        color: #4b90c8;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 1.5rem 0 0.8rem 0;
        border-bottom: 1px solid #1e2535;
        padding-bottom: 0.5rem;
    }

    .upload-area {
        border: 2px dashed #1e3a5f;
        border-radius: 14px;
        padding: 2rem;
        text-align: center;
        background: #080c14;
        transition: border-color 0.2s;
    }

    .info-pill {
        display: inline-block;
        background: #1a2332;
        border: 1px solid #2a3f5f;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.78rem;
        color: #7a9bbf;
        margin: 2px;
    }

    .sidebar-model-info {
        background: #0d1520;
        border: 1px solid #1e2d45;
        border-radius: 10px;
        padding: 1rem;
        font-size: 0.82rem;
        color: #7a9bbf;
        line-height: 1.8;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0d4f8c, #0a3d6e);
        color: white;
        border: 1px solid #1a6bb5;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1a6bb5, #0d4f8c);
        border-color: #2a8fd4;
    }

    div[data-testid="stFileUploader"] {
        background: #080c14;
        border: 2px dashed #1e3a5f;
        border-radius: 12px;
        padding: 1rem;
    }

    .warning-banner {
        background: linear-gradient(135deg, #1c1400, #261c00);
        border: 1px solid #713f12;
        border-radius: 10px;
        padding: 0.8rem 1.2rem;
        color: #fbbf24;
        font-size: 0.82rem;
        margin-top: 1rem;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────
# CONSTANTS
# ───────────────────────────────────────────────────────────
MODEL_PATH     = Path("outputs/pneumonia_classifier_v2.keras")
THRESHOLD_PATH = Path("outputs/threshold.json")
IMG_SIZE       = (300, 300)
LAST_CONV      = "top_conv"  # inside efficientnetb3 sub-model

# ───────────────────────────────────────────────────────────
# LOAD MODEL & THRESHOLD (cached)
# ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_and_threshold():
    model = tf.keras.models.load_model(MODEL_PATH)
    threshold = 0.5
    auc_val   = None
    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH) as f:
            data = json.load(f)
        threshold = data["threshold"]
        auc_val   = data.get("auc")
    return model, threshold, auc_val

# ───────────────────────────────────────────────────────────
# GRAD-CAM
# ───────────────────────────────────────────────────────────
def get_gradcam_heatmap(model, img_array, last_conv_layer_name):
    """
    Grad-CAM using two separate sub-models:
      - conv_model : input -> last conv feature maps  (inside EfficientNet)
      - full_model : those feature maps -> final prediction
    This avoids all cross-graph tensor issues.
    """
    efficientnet = model.get_layer("efficientnetb3")

    # Sub-model 1: raw image -> conv feature maps
    conv_model = tf.keras.models.Model(
        inputs  = efficientnet.inputs,
        outputs = efficientnet.get_layer(last_conv_layer_name).output,
    )

    # Sub-model 2: conv feature maps -> final sigmoid output
    # We rebuild the head layers manually
    feature_input = tf.keras.Input(
        shape=conv_model.output.shape[1:]
    )
    x = feature_input
    # Walk through outer model layers after efficientnetb3
    head_layers = model.layers[model.layers.index(model.get_layer("efficientnetb3")) + 1:]
    for layer in head_layers:
        x = layer(x)
    classifier_model = tf.keras.models.Model(inputs=feature_input, outputs=x)

    img_tensor = tf.cast(img_array, tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(img_tensor, training=False)
        tape.watch(conv_outputs)
        predictions  = classifier_model(conv_outputs, training=False)
        loss         = predictions[:, 0]

    grads    = tape.gradient(loss, conv_outputs)
    pooled   = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_outputs[0]
    heatmap  = conv_out @ pooled[..., tf.newaxis]
    heatmap  = tf.squeeze(heatmap)
    heatmap  = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(img_array, heatmap, alpha=0.45):
    heatmap_uint8  = np.uint8(255 * heatmap)
    jet_colors     = cm.get_cmap("jet")(np.arange(256))[:, :3]
    jet_heatmap    = jet_colors[heatmap_uint8]
    jet_img        = keras_image.array_to_img(jet_heatmap)
    jet_img        = jet_img.resize((img_array.shape[1], img_array.shape[0]))
    jet_arr        = keras_image.img_to_array(jet_img)
    orig           = img_array.astype("float32")
    blended        = jet_arr * alpha + orig * (1 - alpha)
    blended        = np.clip(blended / blended.max() * 255, 0, 255).astype("uint8")
    return blended

def predict_and_gradcam(model, pil_image, threshold):
    img_resized = pil_image.resize(IMG_SIZE)
    img_arr     = keras_image.img_to_array(img_resized)   # 0-255
    img_exp     = np.expand_dims(img_arr, axis=0)

    prob    = float(model.predict(img_exp, verbose=0)[0][0])
    label   = "PNEUMONIA" if prob >= threshold else "NORMAL"
    conf    = prob if prob >= threshold else 1 - prob

    heatmap = get_gradcam_heatmap(model, img_exp, LAST_CONV)
    overlay = overlay_heatmap(img_arr, heatmap)

    return label, prob, conf, heatmap, overlay, img_arr.astype("uint8")

def arr_to_pil(arr):
    return Image.fromarray(arr)

def heatmap_to_pil(heatmap):
    jet_colors  = cm.get_cmap("jet")(np.arange(256))[:, :3]
    heatmap_u8  = np.uint8(255 * heatmap)
    colored     = np.uint8(jet_colors[heatmap_u8] * 255)
    return Image.fromarray(colored)

# ───────────────────────────────────────────────────────────
# SIDEBAR
# ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🫁 Pneumonia Classifier")
    st.markdown("---")

    model_ok = MODEL_PATH.exists()
    if model_ok:
        try:
            model, threshold, auc_val = load_model_and_threshold()
            st.success("Model loaded", icon="✅")
        except Exception as e:
            st.error(f"Failed to load model:\n{e}")
            model = None
    else:
        st.error(f"Model not found at:\n`{MODEL_PATH}`")
        model = None

    st.markdown('<div class="section-title">Model Info</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sidebar-model-info">
        🏗️ <b>Architecture</b>: EfficientNetB3<br>
        📐 <b>Input size</b>: 300 × 300<br>
        🎯 <b>Threshold</b>: {threshold:.2f}<br>
        📊 <b>Test AUC</b>: {f"{auc_val:.4f}" if auc_val else "N/A"}<br>
        🏷️ <b>Classes</b>: NORMAL / PNEUMONIA
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Settings</div>', unsafe_allow_html=True)
    custom_thresh = st.slider(
        "Classification Threshold",
        min_value=0.10, max_value=0.90,
        value=float(threshold), step=0.01,
        help="Lower = more sensitive to pneumonia (fewer missed cases, more false alarms)"
    )
    show_gradcam = st.toggle("Show Grad-CAM", value=True)
    gradcam_alpha = st.slider("Heatmap Opacity", 0.2, 0.8, 0.45, 0.05,
                               disabled=not show_gradcam)

    st.markdown('<div class="section-title">About</div>', unsafe_allow_html=True)
    st.caption(
        "Grad-CAM highlights the lung regions that most influenced the prediction. "
        "Red/yellow = high activation. Use alongside clinical judgment — not a substitute for medical diagnosis."
    )

# ───────────────────────────────────────────────────────────
# MAIN — HERO
# ───────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="badge">AI · MEDICAL IMAGING · DEEP LEARNING</div>
    <h1>🫁 Pneumonia X-Ray Classifier</h1>
    <p>Upload a chest X-ray image to instantly detect pneumonia using EfficientNetB3
    with Grad-CAM visual explanations — highlighting the exact lung regions that influenced the prediction.</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("⚠️ Cannot run inference — model file not found. Train the model first using `train_pneumonia_cnn.py`.")
    st.stop()

# ───────────────────────────────────────────────────────────
# UPLOAD
# ───────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Upload X-Ray Image</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drop a chest X-ray here (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded is None:
    st.markdown("""
    <div style="text-align:center; padding: 2rem; color: #4b6080;">
        <div style="font-size:3rem;">📤</div>
        <div style="font-size:1rem; margin-top:0.5rem;">Upload a chest X-ray image above to get started</div>
        <div style="font-size:0.8rem; margin-top:0.3rem; color:#2d4a6b;">Supports JPG and PNG formats</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ───────────────────────────────────────────────────────────
# RUN INFERENCE
# ───────────────────────────────────────────────────────────
pil_image = Image.open(uploaded).convert("RGB")

with st.spinner("Analyzing X-ray..."):
    label, prob, conf, heatmap, overlay, orig_arr = predict_and_gradcam(
        model, pil_image, custom_thresh
    )

# ───────────────────────────────────────────────────────────
# RESULT CARD
# ───────────────────────────────────────────────────────────
card_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
icon       = "🔴" if label == "PNEUMONIA" else "🟢"
risk_level = "HIGH RISK" if label == "PNEUMONIA" else "LOW RISK"

st.markdown(f"""
<div class="result-card {card_class}">
    <div style="font-size:2.5rem">{icon}</div>
    <div class="result-label">{label}</div>
    <div class="result-sub">{risk_level} &nbsp;·&nbsp; Confidence: {conf*100:.1f}%</div>
    <div class="result-sub" style="margin-top:0.5rem; font-size:0.78rem;">
        P(pneumonia) = {prob:.4f} &nbsp;|&nbsp; Threshold = {custom_thresh:.2f}
    </div>
</div>
""", unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────
# METRICS ROW
# ───────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-val">{conf*100:.1f}%</div>
        <div class="metric-lbl">Confidence</div>
    </div>""", unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-val">{prob:.4f}</div>
        <div class="metric-lbl">P(Pneumonia)</div>
    </div>""", unsafe_allow_html=True)
with m3:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-val">{custom_thresh:.2f}</div>
        <div class="metric-lbl">Threshold</div>
    </div>""", unsafe_allow_html=True)
with m4:
    auc_display = f"{auc_val:.4f}" if auc_val else "N/A"
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-val">{auc_display}</div>
        <div class="metric-lbl">Model AUC</div>
    </div>""", unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────
# IMAGE PANELS
# ───────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Visual Analysis</div>', unsafe_allow_html=True)

if show_gradcam:
    # Recompute overlay with custom alpha from slider
    overlay = overlay_heatmap(orig_arr, heatmap, alpha=gradcam_alpha)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(pil_image, caption="Original X-Ray", use_container_width=True)
    with col2:
        st.image(heatmap_to_pil(heatmap), caption="Grad-CAM Heatmap", use_container_width=True)
    with col3:
        st.image(arr_to_pil(overlay), caption="Overlay (Heatmap + X-Ray)", use_container_width=True)

    st.markdown("""
    <div style="background:#0d1520; border:1px solid #1e2d45; border-radius:8px;
                padding:0.8rem 1.2rem; font-size:0.82rem; color:#7a9bbf; margin-top:0.5rem;">
        <b style="color:#4b90c8;">How to read Grad-CAM:</b>
        🔴 Red/Yellow = regions with <b>highest influence</b> on the prediction &nbsp;·&nbsp;
        🔵 Blue = low influence &nbsp;·&nbsp;
        For pneumonia, expect activation in the <b>lung fields</b> (consolidation, infiltrates, haziness).
    </div>
    """, unsafe_allow_html=True)
else:
    st.image(pil_image, caption="Original X-Ray", use_container_width=True)

# ───────────────────────────────────────────────────────────
# PROBABILITY BAR
# ───────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Prediction Probability</div>', unsafe_allow_html=True)

bar_col1, bar_col2 = st.columns([3, 1])
with bar_col1:
    normal_prob = 1 - prob
    st.markdown(f"""
    <div style="margin: 0.5rem 0;">
        <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#9ca3af; margin-bottom:4px;">
            <span>🟢 NORMAL</span><span>{normal_prob*100:.1f}%</span>
        </div>
        <div style="background:#1f2937; border-radius:6px; height:12px; overflow:hidden;">
            <div style="background:linear-gradient(90deg,#16a34a,#4ade80);
                        width:{normal_prob*100:.1f}%; height:100%; border-radius:6px;
                        transition:width 0.5s;"></div>
        </div>
    </div>
    <div style="margin: 0.5rem 0;">
        <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#9ca3af; margin-bottom:4px;">
            <span>🔴 PNEUMONIA</span><span>{prob*100:.1f}%</span>
        </div>
        <div style="background:#1f2937; border-radius:6px; height:12px; overflow:hidden;">
            <div style="background:linear-gradient(90deg,#dc2626,#f87171);
                        width:{prob*100:.1f}%; height:100%; border-radius:6px;
                        transition:width 0.5s;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────
# DISCLAIMER
# ───────────────────────────────────────────────────────────
st.markdown("""
<div class="warning-banner">
    ⚠️ <b>Medical Disclaimer:</b> This tool is for research and educational purposes only.
    It is <b>not a substitute for professional medical diagnosis</b>.
    Always consult a qualified radiologist or physician for clinical decisions.
</div>
""", unsafe_allow_html=True)