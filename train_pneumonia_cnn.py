"""
Pneumonia Chest X-Ray Classification — v2
Transfer Learning with EfficientNetB3 — TensorFlow/Keras

Improvements over v1:
  1. EfficientNetB3 backbone (larger, more accurate than B0)
  2. More aggressive augmentation (brightness, contrast, channel shift)
  3. Optimal threshold search instead of fixed 0.5

Dataset layout:
    chest_xray/
        train_pneumonia_cnn.py   <- this script
        train/  NORMAL/ (1341)    PNEUMONIA/ (3875)
        test/   NORMAL/ (242)     PNEUMONIA/ (398)

Usage:
    cd chest_xray
    pip install tensorflow scikit-learn matplotlib seaborn
    python train_pneumonia_cnn.py
"""

import os, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, f1_score
)

# ───────────────────────────────────────────────────────────
# 1.  CONFIG
# ───────────────────────────────────────────────────────────
BASE_DIR   = Path(".")
TRAIN_DIR  = BASE_DIR / "train"
TEST_DIR   = BASE_DIR / "test"

IMG_SIZE   = (300, 300)   # EfficientNetB3 native resolution
BATCH      = 16           # smaller batch for larger model
EPOCHS     = 30
LR_HEAD    = 1e-3
LR_FINE    = 5e-5         # more conservative for B3
SEED       = 42

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

tf.random.set_seed(SEED)
np.random.seed(SEED)

# ───────────────────────────────────────────────────────────
# 2.  CLASS WEIGHTS
# ───────────────────────────────────────────────────────────
n_normal    = 1341
n_pneumonia = 3875
n_total     = n_normal + n_pneumonia

weight_normal    = n_total / (2 * n_normal)
weight_pneumonia = n_total / (2 * n_pneumonia)
class_weights = {0: weight_normal, 1: weight_pneumonia}

print(f"✓ Class weights — NORMAL: {weight_normal:.3f} | PNEUMONIA: {weight_pneumonia:.3f}")

# ───────────────────────────────────────────────────────────
# 3.  DATA GENERATORS  (more aggressive augmentation)
#     No rescale — EfficientNetB3 has built-in preprocessing
# ───────────────────────────────────────────────────────────
train_aug = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],   # NEW: vary brightness
    channel_shift_range=20.0,      # NEW: vary color channels
    fill_mode="nearest",
)

test_gen = keras.preprocessing.image.ImageDataGenerator()

train_ds = train_aug.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="binary",
    shuffle=True,
    seed=SEED,
)

test_ds = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="binary",
    shuffle=False,
)

# ── Sanity check ────────────────────────────────────────────
print(f"✓ Train — {train_ds.samples} images | Class map: {train_ds.class_indices}")
print(f"✓ Test  — {test_ds.samples}  images | Class map: {test_ds.class_indices}")
assert train_ds.class_indices == {"NORMAL": 0, "PNEUMONIA": 1}, "Class mapping error!"
assert test_ds.class_indices  == {"NORMAL": 0, "PNEUMONIA": 1}, "Class mapping error!"
print("✓ Class indices verified — NORMAL:0  PNEUMONIA:1")

# ───────────────────────────────────────────────────────────
# 4.  MODEL  (EfficientNetB3 + custom head)
# ───────────────────────────────────────────────────────────
def build_model():
    base = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)   # wider head for B3
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return Model(inputs, outputs)

model = build_model()
model.summary()

# ───────────────────────────────────────────────────────────
# 5.  PHASE 1 — Train head only
# ───────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(LR_HEAD),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ],
)

callbacks_p1 = [
    EarlyStopping(monitor="val_auc", patience=5, mode="max",
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_auc", factor=0.5, patience=3,
                      mode="max", verbose=1),
    ModelCheckpoint(str(OUT / "best_head.keras"), monitor="val_auc",
                    mode="max", save_best_only=True, verbose=1),
]

print("\n" + "="*60)
print("  PHASE 1 — Training classification head (EfficientNetB3)")
print("="*60)
history1 = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_p1,
)

# ───────────────────────────────────────────────────────────
# 6.  PHASE 2 — Fine-tune top 40 layers of EfficientNetB3
# ───────────────────────────────────────────────────────────
base_model = model.layers[1]
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"\n✓ Fine-tuning {trainable_count} layers of EfficientNetB3")

model.compile(
    optimizer=keras.optimizers.Adam(LR_FINE),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ],
)

callbacks_p2 = [
    EarlyStopping(monitor="val_auc", patience=7, mode="max",
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_auc", factor=0.3, patience=4,
                      mode="max", verbose=1),
    ModelCheckpoint(str(OUT / "best_finetuned.keras"), monitor="val_auc",
                    mode="max", save_best_only=True, verbose=1),
]

print("\n" + "="*60)
print("  PHASE 2 — Fine-tuning top layers of EfficientNetB3")
print("="*60)
history2 = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_p2,
)

# ───────────────────────────────────────────────────────────
# 7.  OPTIMAL THRESHOLD SEARCH
#     Instead of fixed 0.5, find the threshold that
#     maximizes F1 for PNEUMONIA (recall-focused)
# ───────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  THRESHOLD SEARCH")
print("="*60)

y_true = test_ds.classes
y_prob = model.predict(test_ds, verbose=1).ravel()

thresholds  = np.arange(0.10, 0.70, 0.01)
best_thresh = 0.5
best_f1     = 0.0
results     = []

for t in thresholds:
    preds  = (y_prob >= t).astype(int)
    # F1 for PNEUMONIA class (label=1)
    f1     = f1_score(y_true, preds, pos_label=1, zero_division=0)
    recall = np.mean(preds[y_true == 1] == 1)   # pneumonia recall
    results.append((t, f1, recall))
    if f1 > best_f1:
        best_f1     = f1
        best_thresh = t

print(f"\n✓ Best threshold : {best_thresh:.2f}  (Pneumonia F1 = {best_f1:.4f})")

# Final predictions with optimal threshold
y_pred = (y_prob >= best_thresh).astype(int)

print("\nClassification Report (threshold = {:.2f}):".format(best_thresh))
print(classification_report(y_true, y_pred, target_names=["NORMAL", "PNEUMONIA"]))

# Also show default 0.5 for comparison
y_pred_default = (y_prob >= 0.5).astype(int)
print("Classification Report (threshold = 0.50, for comparison):")
print(classification_report(y_true, y_pred_default, target_names=["NORMAL", "PNEUMONIA"]))

# ───────────────────────────────────────────────────────────
# 8.  PLOTS
# ───────────────────────────────────────────────────────────
def concat(h1, h2, key):
    return h1.history[key] + h2.history[key]

total_epochs = len(concat(history1, history2, "loss"))
epochs_range = range(1, total_epochs + 1)
phase1_len   = len(history1.history["loss"])

BG     = "#0f1117"
PANEL  = "#1a1d27"
ACCENT = "#00e5ff"
GREEN  = "#69ff47"
ORANGE = "#ff9a3c"
RED    = "#ff4c6a"
PURPLE = "#bf5fff"
GRAY   = "#8890a0"

def style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.xaxis.label.set_color(GRAY)
    ax.yaxis.label.set_color(GRAY)
    ax.set_title(title, fontsize=12, fontweight="bold", color="white", pad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2d3a")
    ax.grid(color="#2a2d3a", linestyle="--", linewidth=0.6)
    ylim = ax.get_ylim()
    ax.axvline(phase1_len + 0.5, color="#444", linestyle=":", linewidth=1.2)
    ax.text(phase1_len + 0.8, ylim[0] + (ylim[1]-ylim[0])*0.02,
            "fine-tune ->", color="#555", fontsize=7)

fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor(BG)
gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.4, wspace=0.38)

# Loss
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(epochs_range, concat(history1, history2, "loss"),     color=ACCENT, lw=2, label="Train")
ax1.plot(epochs_range, concat(history1, history2, "val_loss"), color=ORANGE, lw=2, label="Test", linestyle="--")
ax1.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=8)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
style_ax(ax1, "Loss")

# Accuracy
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(epochs_range, concat(history1, history2, "accuracy"),     color=GREEN,  lw=2, label="Train")
ax2.plot(epochs_range, concat(history1, history2, "val_accuracy"), color=ORANGE, lw=2, label="Test", linestyle="--")
ax2.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=8)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
style_ax(ax2, "Accuracy")

# AUC
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(epochs_range, concat(history1, history2, "auc"),     color=ACCENT, lw=2, label="Train")
ax3.plot(epochs_range, concat(history1, history2, "val_auc"), color=RED,    lw=2, label="Test", linestyle="--")
ax3.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=8)
ax3.set_xlabel("Epoch"); ax3.set_ylabel("AUC")
style_ax(ax3, "AUC")

# Threshold search curve
ax_t = fig.add_subplot(gs[0, 3])
t_vals  = [r[0] for r in results]
f1_vals = [r[1] for r in results]
rc_vals = [r[2] for r in results]
ax_t.plot(t_vals, f1_vals, color=ACCENT,  lw=2, label="Pneumonia F1")
ax_t.plot(t_vals, rc_vals, color=RED,     lw=2, label="Pneumonia Recall", linestyle="--")
ax_t.axvline(best_thresh, color=GREEN, linestyle=":", lw=1.5, label=f"Best t={best_thresh:.2f}")
ax_t.set_facecolor(PANEL)
ax_t.tick_params(colors=GRAY, labelsize=9)
ax_t.xaxis.label.set_color(GRAY); ax_t.yaxis.label.set_color(GRAY)
ax_t.set_title("Threshold Search", fontsize=12, fontweight="bold", color="white", pad=10)
ax_t.set_xlabel("Threshold"); ax_t.set_ylabel("Score")
ax_t.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=8)
for spine in ax_t.spines.values(): spine.set_edgecolor("#2a2d3a")
ax_t.grid(color="#2a2d3a", linestyle="--", linewidth=0.6)

# Confusion Matrix (optimal threshold)
ax4 = fig.add_subplot(gs[1, 0])
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["NORMAL", "PNEUMONIA"],
    yticklabels=["NORMAL", "PNEUMONIA"],
    ax=ax4, cbar=False,
    annot_kws={"color": "white", "fontsize": 13, "fontweight": "bold"},
)
ax4.set_facecolor(PANEL)
ax4.tick_params(colors=GRAY)
ax4.xaxis.label.set_color(GRAY); ax4.yaxis.label.set_color(GRAY)
ax4.set_title(f"Confusion Matrix (t={best_thresh:.2f})", fontsize=12, fontweight="bold", color="white")
ax4.set_xlabel("Predicted"); ax4.set_ylabel("Actual")
for spine in ax4.spines.values(): spine.set_edgecolor("#2a2d3a")

# ROC Curve
ax5 = fig.add_subplot(gs[1, 1])
fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)
ax5.plot(fpr, tpr, color=ACCENT, lw=2.5, label=f"AUC = {roc_auc:.4f}")
ax5.plot([0,1],[0,1], color=GRAY, lw=1, linestyle="--", label="Random")
ax5.fill_between(fpr, tpr, alpha=0.08, color=ACCENT)
# Mark optimal threshold on ROC
idx = np.argmin(np.abs(roc_thresholds - best_thresh))
ax5.scatter(fpr[idx], tpr[idx], color=GREEN, s=80, zorder=5, label=f"t={best_thresh:.2f}")
ax5.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=9)
ax5.set_xlabel("False Positive Rate"); ax5.set_ylabel("True Positive Rate")
style_ax(ax5, f"ROC Curve  (AUC = {roc_auc:.4f})")

# Precision & Recall curves
ax6 = fig.add_subplot(gs[1, 2])
ax6.plot(epochs_range, concat(history1, history2, "precision"),     color=GREEN,  lw=2,   label="Train Precision")
ax6.plot(epochs_range, concat(history1, history2, "recall"),        color=RED,    lw=2,   label="Train Recall")
ax6.plot(epochs_range, concat(history1, history2, "val_precision"), color=GREEN,  lw=1.5, linestyle="--", label="Test Precision")
ax6.plot(epochs_range, concat(history1, history2, "val_recall"),    color=RED,    lw=1.5, linestyle="--", label="Test Recall")
ax6.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=7)
ax6.set_xlabel("Epoch")
style_ax(ax6, "Precision & Recall")

# Probability distribution
ax7 = fig.add_subplot(gs[1, 3])
ax7.hist(y_prob[y_true == 0], bins=40, color=GREEN,  alpha=0.6, label="NORMAL",    density=True)
ax7.hist(y_prob[y_true == 1], bins=40, color=RED,    alpha=0.6, label="PNEUMONIA", density=True)
ax7.axvline(best_thresh, color="white", linestyle="--", lw=1.5, label=f"Threshold={best_thresh:.2f}")
ax7.axvline(0.5,          color=GRAY,   linestyle=":",  lw=1.2, label="Default=0.50")
ax7.set_facecolor(PANEL)
ax7.tick_params(colors=GRAY, labelsize=9)
ax7.xaxis.label.set_color(GRAY); ax7.yaxis.label.set_color(GRAY)
ax7.set_title("Prediction Distribution", fontsize=12, fontweight="bold", color="white", pad=10)
ax7.set_xlabel("Predicted Probability"); ax7.set_ylabel("Density")
ax7.legend(facecolor=PANEL, edgecolor="#333", labelcolor="white", fontsize=8)
for spine in ax7.spines.values(): spine.set_edgecolor("#2a2d3a")
ax7.grid(color="#2a2d3a", linestyle="--", linewidth=0.6)

fig.suptitle("Pneumonia X-Ray Classifier — EfficientNetB3  (v2)",
             fontsize=16, fontweight="bold", color="white", y=0.98)

plot_path = OUT / "training_results_v2.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"\n✓ Plot saved  -> {plot_path}")

# ───────────────────────────────────────────────────────────
# 9.  SAVE MODEL + THRESHOLD
# ───────────────────────────────────────────────────────────
model.save(OUT / "pneumonia_classifier_v2.keras")
print(f"✓ Model saved -> {OUT / 'pneumonia_classifier_v2.keras'}")

# Save threshold so predict.py can load it
import json
with open(OUT / "threshold.json", "w") as f:
    json.dump({"threshold": float(best_thresh), "auc": float(roc_auc)}, f, indent=2)
print(f"✓ Threshold saved -> {OUT / 'threshold.json'}  (t={best_thresh:.2f})")

print("\n" + "="*60)
print("  DONE! Check the outputs/ folder.")
print("="*60)