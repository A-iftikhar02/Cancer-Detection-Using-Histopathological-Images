# Week 2 Report — Cancer Detection Using Histopathological Images

## 🎯 Objective
The goal of Week 2 was to build a **Convolutional Neural Network (CNN)** that can classify **breast ultrasound images** into:
- **Cancer (benign + malignant)**
- **Healthy (normal)**

This task helped me practice **image preprocessing**, **CNN architecture design**, and **model evaluation**.

---

## 📂 Dataset
- Dataset: **Breast Ultrasound Images (BUSI)** from Kaggle  
- Subset prepared with approx:
  - **Train:** 250 cancer + 250 healthy  
  - **Validation:** ~20% of training data (via ImageDataGenerator split)  
  - **Test:** 50 cancer + 50 healthy  
- Preprocessing:
  - Resized all images to **128×128**
  - Normalized pixel values to **[0,1]**
  - Binary classification (`cancer` vs `healthy`)

---

## ⚙️ Methods
### 1. Baseline CNN (custom)
- 3 convolutional layers with ReLU + MaxPooling  
- Flatten → Dense(128, ReLU) → Dense(1, Sigmoid)  
- Optimizer: Adam  
- Loss: Binary Crossentropy  
- Epochs: 10  

### 2. Transfer Learning (Bonus)
- Pre-trained **VGG16** (ImageNet weights, frozen base layers)  
- Custom classifier head: Flatten → Dense(128, ReLU) → Dense(1, Sigmoid)  
- Same optimizer/loss as CNN  

---

## 📊 Results
- **CNN (custom 3-conv):**  
  - Test Accuracy: **0.9791**

- **Transfer Learning (VGG16):**  
  - Test Accuracy: **0.9838**

---

## 📝 Observations
- The **baseline CNN** already achieved high performance with **97.91% test accuracy**.  
- **Transfer Learning with VGG16** provided a slight improvement, pushing performance to **98.38% test accuracy**.  
- The results show that **even a simple CNN can perform very well on a balanced medical dataset**, but pre-trained models can squeeze out additional performance.  
- For medical tasks, future work should emphasize **precision/recall** and **F1 score** since misclassification costs are high.

---

## ✅ Conclusion
- Learned **image preprocessing** (resizing, normalization) and **CNN model design**.  
- Practiced end-to-end ML workflow for images: **data → model → evaluation → report**.  
- Achieved **97.9% accuracy with CNN** and **98.4% accuracy with Transfer Learning (VGG16)**.  
- Next steps: apply **data augmentation** and **fine-tuning** to improve robustness and generalization further.
