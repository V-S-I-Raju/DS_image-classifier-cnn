import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix

import config
from src.data_loader import load_and_prepare_data
from src.model import get_model


# =========================================================
# EVALUATION ENGINE CLASS
# =========================================================

class ModelEvaluator:
    """
    Comprehensive evaluation system for CNN model.
    """

    def __init__(self, model, x_test, y_test):
        self.model = model
        self.x_test = x_test
        self.y_test = y_test

        self.y_pred = None
        self.y_true = None

        print("[EVAL] Evaluator initialized")


    # =====================================================
    # PREDICTIONS
    # =====================================================

    def generate_predictions(self):
        """
        Generates predictions for test dataset.
        """

        print("[EVAL] Generating predictions...")

        predictions = self.model.predict(self.x_test, verbose=1)

        self.y_pred = np.argmax(predictions, axis=1)
        self.y_true = np.argmax(self.y_test, axis=1)

        print("[EVAL] Predictions generated")

        return self


    # =====================================================
    # ACCURACY SCORE
    # =====================================================

    def compute_accuracy(self):
        """
        Computes raw accuracy.
        """

        accuracy = np.mean(self.y_pred == self.y_true)

        print("\n========== ACCURACY ==========")
        print(f"Test Accuracy: {accuracy * 100:.2f}%")
        print("=============================\n")

        return accuracy


    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================

    def classification_report_output(self):
        """
        Prints detailed classification metrics.
        """

        print("\n========== CLASSIFICATION REPORT ==========\n")

        report = classification_report(
            self.y_true,
            self.y_pred,
            target_names=config.CLASS_NAMES
        )

        print(report)

        report_path = os.path.join(config.OUTPUT_DIR, "classification_report.txt")

        with open(report_path, "w") as f:
            f.write(report)

        print(f"[EVAL] Report saved at {report_path}")

        return report


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    def plot_confusion_matrix(self):
        """
        Generates confusion matrix plot.
        """

        print("[EVAL] Creating confusion matrix...")

        cm = confusion_matrix(self.y_true, self.y_pred)

        plt.figure(figsize=(10, 8))

        sns.heatmap(
            cm,
            annot=False,
            cmap="Blues",
            xticklabels=config.CLASS_NAMES,
            yticklabels=config.CLASS_NAMES
        )

        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        save_path = config.CONFUSION_MATRIX_PATH
        plt.savefig(save_path)
        plt.close()

        print(f"[EVAL] Confusion matrix saved at {save_path}")

        return cm


    # =====================================================
    # PER-CLASS ACCURACY
    # =====================================================

    def per_class_accuracy(self):
        """
        Computes accuracy for each class.
        """

        print("\n========== PER CLASS ACCURACY ==========")

        cm = confusion_matrix(self.y_true, self.y_pred)

        class_accuracy = cm.diagonal() / cm.sum(axis=1)

        for idx, acc in enumerate(class_accuracy):
            print(f"{config.CLASS_NAMES[idx]}: {acc * 100:.2f}%")

        print("========================================\n")

        return class_accuracy


    # =====================================================
    # MISCLASSIFIED IMAGES
    # =====================================================

    def visualize_misclassifications(self, max_samples=16):
        """
        Shows wrongly predicted images.
        """

        print("[EVAL] Visualizing misclassifications...")

        mis_idx = np.where(self.y_pred != self.y_true)[0]

        if len(mis_idx) == 0:
            print("[EVAL] No misclassifications found!")
            return

        plt.figure(figsize=(12, 12))

        for i in range(min(max_samples, len(mis_idx))):
            idx = mis_idx[i]

            img = self.x_test[idx]

            true_label = self.y_true[idx]
            pred_label = self.y_pred[idx]

            plt.subplot(4, 4, i + 1)
            plt.imshow(img)

            plt.title(
                f"T:{config.CLASS_NAMES[true_label]}\nP:{config.CLASS_NAMES[pred_label]}",
                color="red"
            )

            plt.axis("off")

        save_path = os.path.join(config.PLOTS_DIR, "misclassifications.png")

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"[EVAL] Misclassification plot saved at {save_path}")


    # =====================================================
    # SAMPLE PREDICTIONS GRID
    # =====================================================

    def visualize_predictions(self, num_samples=25):
        """
        Displays correct vs predicted samples.
        """

        print("[EVAL] Creating prediction grid...")

        indices = np.random.choice(len(self.x_test), num_samples)

        plt.figure(figsize=(10, 10))

        for i, idx in enumerate(indices):

            img = self.x_test[idx]
            true = self.y_true[idx]
            pred = self.y_pred[idx]

            plt.subplot(5, 5, i + 1)
            plt.imshow(img)

            color = "green" if true == pred else "red"

            plt.title(
                f"T:{config.CLASS_NAMES[true]}\nP:{config.CLASS_NAMES[pred]}",
                color=color,
                fontsize=8
            )

            plt.axis("off")

        save_path = config.PREDICTIONS_PATH

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"[EVAL] Prediction grid saved at {save_path}")


    # =====================================================
    # FULL PIPELINE
    # =====================================================

    def run_full_evaluation(self):
        """
        Executes all evaluation steps.
        """

        self.generate_predictions()
        self.compute_accuracy()
        self.classification_report_output()
        self.plot_confusion_matrix()
        self.per_class_accuracy()
        self.visualize_misclassifications()
        self.visualize_predictions()

        print("\n[EVAL] Full evaluation completed successfully")


# =========================================================
# FUNCTIONAL ENTRY POINT
# =========================================================

def evaluate_model(model):
    """
    Loads test data and runs evaluation.
    """

    x_train, x_test, y_train, y_test, _ = load_and_prepare_data()

    evaluator = ModelEvaluator(model, x_test, y_test)

    evaluator.run_full_evaluation()

    return evaluator