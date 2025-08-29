# 🩺 Week 2 — Cancer Detection with CNNs (BUSI Ultrasound)

This repository contains the Week-2 deliverable for the **DevelopersHub Internship (AI/ML)**.  
Goal: learn **image preprocessing** and **Convolutional Neural Networks (CNNs)** by training a simple baseline and a **Transfer Learning** model (VGG16) on a small medical imaging dataset.

---

## 📂 Project Structure

WEEK2-cancer-cnn/
├─ data/
│ ├─ train/
│ │ ├─ cancer/ # images
│ │ └─ healthy/ # images
│ └─ test/
│ ├─ cancer/
│ └─ healthy/
├─ notebooks/
│ ├─ 01_data_setup.ipynb # Load, split, sanity checks, stats
│ ├─ 02_cnn_training.ipynb # 3-conv CNN (baseline), 10 epochs
│ ├─ 03_evaluation.ipynb # curves, test metrics, confusion matrix
│ └─ 04_transfer_learning.ipynb # VGG16 (frozen base) + small head
├─ week2_report.md # 1-page summary (filled with results)
└─ README.md # this file

markdown
Copy code

---

## 🧠 Dataset

- **Name:** BUSI (Breast Ultrasound Images) — *binary* (cancer vs healthy)
- **Input size:** `128×128×3` (RGB)
- **Split (counts):**
  - **Train:** 690 (cancer **477**, healthy **213**)
  - **Val:** 172 (cancer **119**, healthy **53**) — via `validation_split=0.2`
  - **Test:** 862 (cancer **596**, healthy **266**)
- **Class mapping:** `{'cancer': 0, 'healthy': 1}`

> 📌 The original brief mentions *histopathological* images; here we used **ultrasound (BUSI)**. The pipeline is identical; only the source & preprocessing differ.

---

## ⚙️ Environment & Setup

- Python 3.10+
- TensorFlow / Keras, NumPy, Matplotlib, scikit-learn

```bash
pip install tensorflow numpy matplotlib scikit-learn
Ensure your folders look like:

markdown

data/
├─ train/
│  ├─ cancer/*.png|jpg
│  └─ healthy/*.png|jpg
└─ test/
   ├─ cancer/*.png|jpg
   └─ healthy/*.png|jpg

---
▶️ How to Run
1) Data setup
Open notebooks/01_data_setup.ipynb and run all cells:

Loads images via ImageDataGenerator(rescale=1./255, validation_split=0.2)

Resizes to 128×128, forces RGB

Prints counts & class balance

Saves small stats file for reference

2) Baseline CNN (3 conv layers)
Open notebooks/02_cnn_training.ipynb:

Architecture: Conv32 → MP → Conv64 → MP → Conv128 → MP → Flatten → Dropout(0.3) → Dense(128) → Dense(1, sigmoid)

Loss/Opt: Binary Cross-Entropy / Adam(1e-3)

10 epochs with callbacks (EarlyStopping / ReduceLROnPlateau / ModelCheckpoint)

Saves: cnn_busi_best.h5, cnn_busi_last.h5, cnn_busi_history.npz

Evaluate in notebooks/03_evaluation.ipynb:

Plots accuracy & loss curves

Builds a test loader (128×128, rescale=1./255)

Prints Test Accuracy/Loss

(Optional) Confusion matrix & classification report

3) Bonus — Transfer Learning (VGG16)
Open notebooks/04_transfer_learning.ipynb:

Keep it simple (used here): input 128×128, rescale=1./255

VGG16 base frozen, head: Flatten → Dense(128) → Dropout(0.3) → Dense(1, sigmoid)

Loss/Opt: Binary Cross-Entropy / Adam(1e-4)

10 epochs + callbacks

Evaluate on 128×128 test loader with rescale=1./255

✅ If you later switch to 224×224, use preprocess_input (not rescale) consistently for train/val/test and set input_shape=(224,224,3).

---
📊 Results (Test Set)
Model	Test Acc	Test Loss
CNN (3-conv, 128×128)	0.6218	1.4517
VGG16 TL (128×128)	0.9559	0.1350

Baseline CNN — Confusion Matrix (['cancer','healthy'])


[[359 237]
 [ 89 177]]
Baseline Classification Report (key):

cancer: precision 0.80, recall 0.60, F1 0.69 (n=596)

healthy: precision 0.43, recall 0.67, F1 0.52 (n=266)

Takeaway: Transfer Learning (VGG16) improved test accuracy by +33.41 points (0.6218 → 0.9559), ~54% relative gain — typical when data is limited.
---
🧪 Reproducibility Notes
Use a fixed SEED=42 (set for NumPy, TF, and the generators).

Keep preprocessing consistent between training and evaluation:

Baseline/TL (this run): 128×128 + rescale=1./255 everywhere.

If using 224×224 with VGG16: use preprocess_input everywhere.

🛠️ Troubleshooting
NameError: VGG16 / preprocess_input → import from:

from tensorflow.keras.applications import VGG16 (128×128 + rescale path), or

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input (224×224 path)

Shape mismatch at evaluation (e.g., 25088 vs 8192) → your test loader size/preprocessing doesn’t match the trained model. Align sizes & preprocessing.

UnicodeEncodeError when saving model.summary() → open file with encoding="utf-8" or use redirect_stdout.

🧾 Report
A concise 1-page summary is provided in week2_report.md (filled with the above results).

🙏 Acknowledgments
BUSI: Breast Ultrasound Images dataset (benign vs malignant)

Keras / TensorFlow for models and training utilities
