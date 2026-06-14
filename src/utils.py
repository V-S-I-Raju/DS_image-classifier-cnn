import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

import config


# =========================
# PLOT TRAINING HISTORY
# =========================

def plot_training_history(history):
    """
    Saves accuracy and loss curves.
    """

    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.title("Accuracy Over Epochs")
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.title("Loss Over Epochs")
    plt.legend()

    plt.tight_layout()

    save_path = config.TRAINING_HISTORY_PATH
    plt.savefig(save_path)
    plt.close()

    print(f"[INFO] Training history saved at {save_path}")


# =========================
# CONFUSION MATRIX PLOT
# =========================

def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Saves confusion matrix heatmap.
    """

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    save_path = config.CONFUSION_MATRIX_PATH
    plt.savefig(save_path)
    plt.close()

    print(f"[INFO] Confusion matrix saved at {save_path}")


# =========================
# PLOT SAMPLE PREDICTIONS
# =========================

def plot_sample_predictions(images, true_labels, pred_labels, class_names, num_samples=16):
    """
    Saves a grid of sample predictions.
    """

    plt.figure(figsize=(12, 12))

    for i in range(num_samples):
        plt.subplot(4, 4, i + 1)
        plt.imshow(images[i])
        plt.axis("off")

        true_name = class_names[true_labels[i]]
        pred_name = class_names[pred_labels[i]]

        color = "green" if true_name == pred_name else "red"

        plt.title(f"T: {true_name}\nP: {pred_name}", color=color, fontsize=9)

    save_path = config.PREDICTIONS_PATH
    plt.savefig(save_path)
    plt.close()

    print(f"[INFO] Sample predictions saved at {save_path}")