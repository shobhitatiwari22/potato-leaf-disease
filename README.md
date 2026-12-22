## 🌿 Potato Leaf Disease Classification using CNN

A 3-block Convolutional Neural Network (CNN) built from scratch with TensorFlow/Keras to classify potato leaf images into Early Blight, Late Blight, and Healthy categories using the PlantVillage dataset.

## 📊 Key Results & Experiments

- **Dataset:** 2,152 potato leaf images from PlantVillage (1,722 training / 430 validation, 80/20 split, 128x128 RGB).
- **Peak Validation Accuracy:** **96.51%** (Validation Loss: 0.0872) at Epoch 19 (97.50% training accuracy).
- **Key Findings:**
	-Removing 'BatchNormalization' increased Epoch 1 validation accuracy from 46.5% to 86.51% by preventing early validation drift on an imbalanced dataset.
	- Scaling from 2 to 3 'Conv2D' blocks (32 → 64 → 128) boosted validation accuracy from 92.09% to 96.51% and reduced validation loss from 0.2981 to 0.0872.
	- Applied 'EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)' to capture optimal weights before overfitting.
	- Visualized intermediate Conv2D feature maps to inspect edge, vein, and lesion extraction.

  ---

## 🧠 Model Architecture

- **Conv Block 1:** Conv2D(32, (3,3), activation='relu') → MaxPooling2D(2,2)
- **Conv Block 2:** Conv2D(64, (3,3), activation='relu') → MaxPooling2D(2,2)
- **Conv Block 3:** Conv2D(128, (3,3), activation='relu') → MaxPooling2D(2,2)
- **Classification Head:** Flatten() → Dense(128, activation='relu') → Dropout(0.3) → Dense(3, activation='softmax')
- **Optimizer & Loss:** Adam (categorical_crossentropy)

---

## 🖼️ Visual Outputs


### 1. Sample Predictions (Unseen Validation Leaves — 98% to 100% Confidence)

<img width="919" height="982" alt="image" src="https://github.com/user-attachments/assets/96fedf34-9166-4f5c-8a85-246848bfd0fc" />

### 2. First Convolutional Layer Feature Maps

<img width="793" height="890" alt="image" src="https://github.com/user-attachments/assets/d000de97-a5cc-4f87-b077-8014227a98aa" />

### 3. Training vs. Validation Accuracy

<img width="855" height="545" alt="image" src="https://github.com/user-attachments/assets/de3ffd13-d84b-4b8e-b9f7-794351ab1d98" />

---

## 🛠️ Tech Stack

- Python 3
- TensorFlow / Keras
- NumPy & Matplotlib

---

## 🚀 Future Improvements

• Address the Potato___healthy class imbalance (152 images vs. 1,000 per blight class) using class_weight.
