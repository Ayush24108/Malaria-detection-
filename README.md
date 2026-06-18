# Malaria Cell Classification Using EfficientNetB0

## Overview

This project focuses on the automatic detection of malaria-infected blood cells using Deep Learning and Transfer Learning techniques.

A pre-trained EfficientNetB0 model was fine-tuned on microscopic blood cell images to classify cells into:

* Parasitized (Malaria Infected)
* Uninfected (Healthy)

The model aims to assist medical diagnosis by providing fast and accurate malaria detection from blood smear images.

---

## Dataset

Dataset Source:

* NIH Malaria Cell Images Dataset
* Downloaded using KaggleHub

Dataset Classes:

* Parasitized
* Uninfected

### Dataset Statistics

| Class       | Images |
| ----------- | ------ |
| Parasitized | 13,780 |
| Uninfected  | 13,780 |
| Total       | 27,560 |

The dataset is perfectly balanced, eliminating the need for additional sampling techniques.

---

## Technologies Used

* Python
* TensorFlow / Keras
* EfficientNetB0
* NumPy
* OpenCV
* Matplotlib
* Seaborn
* Scikit-Learn
* KaggleHub

---

## Data Preprocessing

### Image Configuration

```python
IMG_SIZE = (128, 128)
BATCH_SIZE = 64
```

### Data Augmentation

The following augmentation techniques were applied:

* Random Rotation
* Zoom Augmentation
* Horizontal Flip
* Vertical Flip
* Width Shift
* Height Shift

### Preprocessing

Images were normalized using EfficientNet's preprocessing function:

```python
preprocess_input()
```

### Dataset Split

| Dataset    | Images |
| ---------- | ------ |
| Training   | 22,048 |
| Validation | 5,510  |

Split Ratio:

* Training = 80%
* Validation = 20%

---

## Model Architecture

### Base Model

EfficientNetB0 (Pre-trained on ImageNet)

```python
EfficientNetB0(
    weights='imagenet',
    include_top=False
)
```

### Custom Classification Head

```python
GlobalAveragePooling2D
Dense(256, ReLU)
Dropout(0.5)

Dense(128, ReLU)
Dropout(0.3)

Dense(1, Sigmoid)
```

### Output Layer

Binary Classification

```python
Dense(1, activation='sigmoid')
```

---

## Training Strategy

The model was trained in two phases.

---

### Phase 1: Feature Extraction

Frozen EfficientNetB0 layers

Training only the custom classification head.

#### Optimizer

```python
Adam(learning_rate=1e-3)
```

#### Callbacks

* EarlyStopping
* ReduceLROnPlateau
* ModelCheckpoint

#### Results

| Metric              | Value  |
| ------------------- | ------ |
| Validation Accuracy | 92.18% |
| Validation AUC      | 97.67% |
| Validation Loss     | 0.1968 |

---

### Phase 2: Fine-Tuning

The last 30 layers of EfficientNetB0 were unfrozen.

#### Optimizer

```python
Adam(learning_rate=1e-5)
```

A smaller learning rate was used to preserve learned ImageNet features.

#### Results

| Metric              | Value  |
| ------------------- | ------ |
| Validation Accuracy | 91.80% |
| Validation AUC      | 97.63% |
| Validation Loss     | 0.1988 |

---

## Model Evaluation

### Classification Report

| Class       | Precision | Recall | F1-Score |
| ----------- | --------- | ------ | -------- |
| Parasitized | 0.94      | 0.89   | 0.92     |
| Uninfected  | 0.89      | 0.95   | 0.92     |

### Overall Performance

| Metric            | Score |
| ----------------- | ----- |
| Accuracy          | 92%   |
| Macro F1 Score    | 0.92  |
| Weighted F1 Score | 0.92  |
| AUC Score         | 0.976 |

---

## Confusion Matrix

A confusion matrix was generated to evaluate classification performance.

The model achieved:

* High True Positive Rate
* High True Negative Rate
* Balanced performance across both classes

Generated Output:

```text
confusion_matrix.png
```

---

## Model Interpretability using Grad-CAM

To improve explainability, Grad-CAM visualization was implemented.

Grad-CAM highlights image regions that contribute most to the model's prediction.

Benefits:

* Improves model transparency.
* Helps verify that the network focuses on infected cell regions.
* Useful for healthcare applications requiring interpretability.

Generated Output:

```text
gradcam.png
```

---

## Training Curves

Training and validation curves were generated for:

* Accuracy
* AUC
* Loss

Outputs:

```text
curve_accuracy.png
curve_auc.png
curve_loss.png
```

These plots help analyze convergence and overfitting.

---

## Saved Models

The following files were saved after training:

```text
malaria_model.keras
best_phase1.keras
best_final.keras
training_history.pkl
```

### Model Saving

```python
model.save("malaria_model.keras")
```

### Model Loading

```python
from tensorflow.keras.models import load_model

model = load_model("malaria_model.keras")
```

---

## Project Structure

```text
Malaria-Cell-Classification/
│
├── malaria_model.keras
├── best_phase1.keras
├── best_final.keras
├── training_history.pkl
├── README.md
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── gradcam.png
│   ├── curve_accuracy.png
│   ├── curve_auc.png
│   └── curve_loss.png
│
└── notebook/
    └── malaria_classification.ipynb
```

---

## Key Features

* Transfer Learning using EfficientNetB0
* Data Augmentation
* Two-Phase Training Strategy
* Early Stopping
* Learning Rate Scheduling
* Model Checkpointing
* Confusion Matrix Analysis
* Grad-CAM Explainability
* High Accuracy Malaria Detection

---

## Future Improvements

* Deploy model using Streamlit or Flask.
* Convert model to TensorFlow Lite for mobile deployment.
* Add support for multi-class parasite detection.
* Experiment with EfficientNetB3/B4 and Vision Transformers.
* Integrate real-time microscope image prediction.

---

## Conclusion

This project demonstrates the effectiveness of Transfer Learning for medical image classification. Using EfficientNetB0 and a two-stage training approach, the model achieved approximately 92% classification accuracy and a validation AUC of 97.6%.

The integration of Grad-CAM further enhances model interpretability, making the solution suitable for healthcare-oriented AI applications where transparency and reliability are critical.
