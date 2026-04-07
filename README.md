# 🫁 Pneumonia X-Ray Classifier (EfficientNetB3 + Grad-CAM)

An advanced **Deep Learning web application** that detects **Pneumonia from Chest X-ray images** using **EfficientNetB3** and provides **visual explanations (Grad-CAM)** to highlight affected lung regions.

---

## 🚀 Features

* 🧠 **Transfer Learning with EfficientNetB3**
* 📊 **Binary Classification** (NORMAL vs PNEUMONIA)
* 🎯 **Optimized Threshold Selection** (not fixed 0.5)
* 🔥 **Grad-CAM Visualization** for model interpretability
* 🌐 **Interactive Web App using Streamlit**
* 📈 **Training Metrics & Performance Graphs**
* 🎛️ Adjustable prediction threshold (user-controlled)

---

## 🖼️ Demo

Upload a chest X-ray image and get:

* ✅ Prediction (NORMAL / PNEUMONIA)
* 📊 Probability score
* 🔥 Heatmap highlighting affected regions

---

## 📁 Project Structure

```
chest_xray/
│
├── app.py                      # Streamlit web app
├── train_pneumonia_cnn.py      # Model training script
├── README.md
├── requirements.txt
├── .gitignore
│
└── outputs/
    ├── pneumonia_classifier_v2.keras   # Trained model
    ├── threshold.json                  # Optimal threshold
    └── training_results_v2.png         # Training graphs
```

---

## ⚙️ Tech Stack

* Python 🐍
* TensorFlow / Keras
* EfficientNetB3 (Transfer Learning)
* Streamlit (Web App)
* NumPy, Matplotlib, Seaborn
* Scikit-learn

---

## 🧠 Model Details

* **Architecture**: EfficientNetB3 (pretrained on ImageNet)
* **Input Size**: 300 × 300
* **Training Strategy**:

  * Phase 1: Train classification head
  * Phase 2: Fine-tune top layers
* **Class Imbalance Handling**: Class Weights
* **Evaluation Metrics**:

  * Accuracy
  * Precision
  * Recall
  * AUC
* **Threshold Optimization**:

  * Best threshold selected using **F1-score (Pneumonia class)**

---

## 📊 Results

* 📈 High AUC score on test dataset
* 🔍 Improved recall for pneumonia detection
* 🎯 Better decision-making using optimized threshold

---

## 🖥️ Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/your-username/pneumonia-xray-classifier.git
cd pneumonia-xray-classifier
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧪 Run the Application

```bash
streamlit run app.py
```

---

## 🏋️ Train the Model

```bash
python train_pneumonia_cnn.py
```

---

## ⚠️ Important Notes

* 📂 Dataset is **not included** due to large size
* 🧠 Model file may not be included in repo
* ▶️ Train the model using the provided script

---

## 📸 Grad-CAM Explanation

Grad-CAM highlights the regions in the X-ray image that influenced the model's prediction.

* 🔴 Red/Yellow → High importance
* 🔵 Blue → Low importance

This improves **model interpretability** in medical imaging.

---

## ⚠️ Medical Disclaimer

This project is for **educational and research purposes only**.
It is **not a substitute for professional medical diagnosis**.
Always consult a qualified healthcare professional.

---


