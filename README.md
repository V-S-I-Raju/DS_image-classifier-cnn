## 🧠 Overview - CNN Image Classification Project (CIFAR-10)

This project is a complete **end-to-end Convolutional Neural Network (CNN) image classification system** built using TensorFlow. The goal was to design a modular, extensible pipeline that goes beyond a simple notebook-style implementation and instead resembles a real-world machine learning codebase.

The system is trained on the **CIFAR-10 dataset**, a standard benchmark dataset consisting of 60,000 small 32×32 color images across 10 classes such as airplanes, cars, birds, cats, and trucks.

Rather than focusing only on achieving accuracy, the design emphasizes:

* Clean modular architecture
* Reusable components
* Full training + evaluation + inference pipeline
* Visualization and experiment tracking
* CLI-based execution control

---

## 📁 Project Structure

```
image-classifier-cnn/
│
├── data/                  # Dataset auto-downloaded (CIFAR-10)
├── outputs/               # All generated outputs
│   ├── plots/             # Training graphs, confusion matrix, predictions
│   ├── model/             # Saved trained model
│   └── logs/              # TensorBoard logs
│
├── src/
│   ├── data_loader.py     # Dataset loading + preprocessing pipeline
│   ├── model.py           # CNN architectures (basic, deep, residual)
│   ├── train.py           # Training engine with callbacks
│   ├── evaluate.py        # Model evaluation + metrics
│   ├── predict.py         # Inference engine
│   └── utils.py           # Visualization utilities
│
├── config.py              # Central configuration file
├── main.py                # Pipeline orchestrator (CLI entry point)
├── requirements.txt       # Dependencies
└── README.md              # Project documentation
```

---

## 🎯 Why this design approach?

Instead of building a single monolithic notebook, the project was structured like a real production ML system.

A few key design choices were made intentionally:

### 1. Modular separation

Each responsibility is isolated:

* Data handling → `data_loader.py`
* Model architecture → `model.py`
* Training logic → `train.py`
* Evaluation → `evaluate.py`
* Inference → `predict.py`

This makes the system easier to debug, extend, and maintain.

---

### 2. Config-driven architecture

All hyperparameters (image size, batch size, epochs, paths) are centralized in `config.py`.

This avoids hardcoding values across files and makes experimentation faster.

---

### 3. Multiple CNN architectures

Instead of a single model, three architectures were implemented:

* **Basic CNN** → baseline performance
* **Deep CNN** → improved feature extraction
* **Residual-style CNN** → more advanced architecture with skip connections

This allows easy comparison between model complexities.

---

### 4. Full ML pipeline (not just training)

The system supports:

* Training with callbacks (early stopping, LR scheduling, checkpointing)
* Evaluation with confusion matrix + classification report
* Prediction with confidence scores
* Visualization of results
* Full pipeline execution from a single command

---

## 📊 Dataset

The project uses the built-in **CIFAR-10 dataset**:

* 10 classes:

  * airplane ✈️
  * automobile 🚗
  * bird 🐦
  * cat 🐱
  * deer 🦌
  * dog 🐶
  * frog 🐸
  * horse 🐴
  * ship 🚢
  * truck 🚚

* 50,000 training images

* 10,000 test images

* Each image is 32×32 RGB

---

## 🧠 Model Architecture Summary

The CNN models are built using:

* Convolutional layers (feature extraction)
* Batch Normalization (training stability)
* MaxPooling (dimensionality reduction)
* Dropout (overfitting prevention)
* Dense layers (classification head)

The deeper variant increases filter depth progressively:

```
32 → 64 → 128 → 256
```

A residual-inspired version introduces skip connections to improve gradient flow and training stability.

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone <repo-url>
cd image-classifier-cnn
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

## 🚀 How to Run

The system is controlled through `main.py`.

### 🔹 Train the model

```
python main.py --mode train --model_type deep
```

### 🔹 Train with data augmentation

```
python main.py --mode train --model_type deep --use_augmentation
```

---

### 🔹 Evaluate trained model

```
python main.py --mode evaluate
```

---

### 🔹 Predict a single image

```
python main.py --mode predict --image_path path/to/image.jpg
```

---

### 🔹 Full pipeline (Train → Evaluate → Predict)

```
python main.py --mode full --model_type deep --image_path path/to/image.jpg
```

---

### 🔹 Benchmark mode

```
python main.py --mode benchmark
```

---

## 📈 Outputs Generated

After execution, the system automatically generates:

### 📊 Training visuals

* Accuracy vs Epoch plot
* Loss curve
* TensorBoard logs

### 📉 Evaluation outputs

* Confusion matrix heatmap
* Classification report
* Per-class accuracy breakdown
* Misclassification samples

### 🔮 Prediction outputs

* Single image prediction visualization
* Batch prediction grids
* Confidence scores

All outputs are stored inside:

```
outputs/
```

---

## 🧪 Key Features

* End-to-end CNN pipeline
* Modular ML architecture
* Multiple model variants
* Data augmentation support
* Automated visualization system
* CLI-based execution
* Experiment reproducibility
* Model checkpointing
* Evaluation + inference pipeline

---

## 🧩 Future Improvements

This system is designed to be extensible. Some natural upgrades include:

* Transfer learning (ResNet, EfficientNet)
* REST API using Flask or FastAPI
* Streamlit UI dashboard
* Real-time webcam classification
* Dockerized deployment
* Hyperparameter tuning (Optuna / Keras Tuner)

---

## 🏁 Final Note

The project was structured to resemble a **small-scale production machine learning system rather than a notebook experiment**. The emphasis was on clarity, modularity, and extensibility so that each component can evolve independently without breaking the rest of the pipeline.

---

Internship ID: CITS4730