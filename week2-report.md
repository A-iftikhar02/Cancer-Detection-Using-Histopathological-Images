# Week 2 — Cancer Detection with CNNs (BUSI Ultrasound)

**Objective**  
Learn image preprocessing and CNN training for cancer detection. Build a simple 3-conv CNN baseline, then a Transfer Learning (TL) model using VGG16. Evaluate with accuracy and loss.

---

## Dataset
- **Name:** BUSI (Breast Ultrasound Images) — benign vs malignant  
- **Subset Size:** Train **690**, Val **172**, Test **862** images  
- **Class Mapping:** `{'cancer': 0, 'healthy': 1}`  
- **Class Balance:**  
  - **Train:** cancer **477**, healthy **213**  
  - **Val:** cancer **119**, healthy **53**  
  - **Test:** cancer **596**, healthy **266**  
- **Input Shape:** 128×128×3 (RGB)

> Note: The brief mentions *histopathological* images. Here we used **ultrasound (BUSI)**. The same pipeline applies; only dataset source/preprocessing differ.

---

## Preprocessing
- **Resize:** 128×128  
- **Normalize:** pixel values to **[0,1]** via `ImageDataGenerator(rescale=1./255)`  
- **Color Mode:** RGB (3 channels)  
- **Split:** `validation_split=0.2` with fixed seed

---

## Models
### Baseline CNN (Keras)
- **Architecture:** `Conv32 → MaxPool → Conv64 → MaxPool → Conv128 → MaxPool → Flatten → Dropout(0.3) → Dense(128) → Dense(1, sigmoid)`  
- **Loss/Opt:** Binary Cross-Entropy / Adam(1e-3)  
- **Training:** 10 epochs + `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`

### Transfer Learning (VGG16)
- **Backbone:** `VGG16(weights="imagenet", include_top=False, input_shape=(128,128,3))` (base frozen)  
- **Head:** `Flatten → Dense(128) → Dropout(0.3) → Dense(1, sigmoid)`  
- **Loss/Opt:** Binary Cross-Entropy / Adam(1e-4)  
- **Training:** 10 epochs + same callbacks

---

## Results

| Model                       |Test Acc| Test Loss |
|---------------------------|-----------|----------|
| CNN (3-conv, 128×128)     |**0.6218** | **1.4517** |
| VGG16 TL (128×128)        |**0.9559** | **0.1350** |

**Baseline CNN – Test confusion matrix** (classes: `['cancer','healthy']`):  
[[359 237]
[ 89 177]]

markdown
Copy code

**Classification report (baseline CNN):**
- cancer: precision **0.80**, recall **0.60**, F1 **0.69** (support 596)  
- healthy: precision **0.43**, recall **0.67**, F1 **0.52** (support 266)  
- accuracy **0.6218**

**Takeaway:** VGG16 TL improved test accuracy by **+33.41 points** (from 0.6218 → 0.9559), i.e., ~**54% relative** gain—consistent with transfer learning outperforming small CNNs on limited medical image data.

---

## Conclusion
- Implemented a complete **image ML workflow**: loading → preprocessing → CNN → TL → evaluation.  
- **VGG16 TL** delivered strong performance (**95.59%** test accuracy) versus the scratch CNN (**62.18%**).

---