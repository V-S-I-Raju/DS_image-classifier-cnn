import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

import config
from src.model import get_model


# =========================================================
# IMAGE PREPROCESSOR
# =========================================================

class ImagePreprocessor:
    """
    Handles preprocessing for inference images.
    """

    def __init__(self):
        self.target_size = (32, 32)

    def load_image(self, image_path):
        """
        Loads image from disk.
        """

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = Image.open(image_path).convert("RGB")
        img = img.resize(self.target_size)

        img_array = np.array(img)

        return img_array

    def normalize(self, img_array):
        """
        Normalizes image to [0,1].
        """

        return img_array.astype("float32") / 255.0

    def preprocess(self, image_path):
        """
        Full preprocessing pipeline.
        """

        img = self.load_image(image_path)
        img = self.normalize(img)

        # Expand dims for batch prediction
        img = np.expand_dims(img, axis=0)

        return img


# =========================================================
# PREDICTION ENGINE
# =========================================================

class Predictor:
    """
    Handles inference and visualization.
    """

    def __init__(self, model):
        self.model = model
        self.class_names = config.CLASS_NAMES
        self.preprocessor = ImagePreprocessor()

        print("[PREDICT] Predictor initialized")


    # =====================================================
    # SINGLE IMAGE PREDICTION
    # =====================================================

    def predict_single(self, image_path, show=True):
        """
        Predict class for a single image.
        """

        img = self.preprocessor.preprocess(image_path)

        predictions = self.model.predict(img, verbose=0)[0]

        predicted_class = np.argmax(predictions)
        confidence = np.max(predictions)

        label = self.class_names[predicted_class]

        print("\n========== PREDICTION ==========")
        print(f"Image: {image_path}")
        print(f"Predicted Class: {label}")
        print(f"Confidence: {confidence * 100:.2f}%")
        print("================================\n")

        if show:
            self._visualize_single(image_path, label, confidence)

        return label, confidence


    # =====================================================
    # BATCH PREDICTION
    # =====================================================

    def predict_batch(self, image_paths):
        """
        Predict multiple images.
        """

        results = []

        for path in image_paths:
            try:
                label, conf = self.predict_single(path, show=False)
                results.append((path, label, conf))
            except Exception as e:
                print(f"[ERROR] Failed on {path}: {e}")

        return results


    # =====================================================
    # VISUALIZATION
    # =====================================================

    def _visualize_single(self, image_path, label, confidence):
        """
        Displays prediction result.
        """

        img = Image.open(image_path).convert("RGB")

        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.title(f"{label} ({confidence*100:.2f}%)", color="green")
        plt.axis("off")

        save_path = os.path.join(config.PLOTS_DIR, "single_prediction.png")
        plt.savefig(save_path)
        plt.close()

        print(f"[PREDICT] Visualization saved at {save_path}")


    # =====================================================
    # TOP-K PREDICTIONS
    # =====================================================

    def predict_top_k(self, image_path, k=3):
        """
        Returns top-K predictions.
        """

        img = self.preprocessor.preprocess(image_path)

        preds = self.model.predict(img, verbose=0)[0]

        top_k_indices = preds.argsort()[-k:][::-1]

        print("\n========== TOP-K PREDICTIONS ==========")

        for idx in top_k_indices:
            print(
                f"{self.class_names[idx]}: {preds[idx] * 100:.2f}%"
            )

        print("=======================================\n")

        return [(self.class_names[i], preds[i]) for i in top_k_indices]


    # =====================================================
    # PREDICTION GRID VISUALIZATION
    # =====================================================

    def visualize_batch_predictions(self, image_paths):
        """
        Shows grid of predictions.
        """

        plt.figure(figsize=(10, 10))

        for i, path in enumerate(image_paths[:25]):

            try:
                img = Image.open(path).convert("RGB")
                img_resized = img.resize((32, 32))
                img_array = np.array(img_resized).astype("float32") / 255.0

                pred = self.model.predict(np.expand_dims(img_array, axis=0), verbose=0)
                class_id = np.argmax(pred)

                plt.subplot(5, 5, i + 1)
                plt.imshow(img)

                plt.title(
                    self.class_names[class_id],
                    fontsize=8
                )

                plt.axis("off")

            except Exception as e:
                print(f"[ERROR] {path}: {e}")

        save_path = os.path.join(config.PLOTS_DIR, "batch_predictions.png")

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"[PREDICT] Batch visualization saved at {save_path}")


# =========================================================
# MODEL LOADER FOR INFERENCE
# =========================================================

def load_trained_model():
    """
    Loads trained model from disk.
    """

    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Train first.")

    model = tf.keras.models.load_model(config.MODEL_PATH)

    print("[PREDICT] Model loaded successfully")

    return model


# =========================================================
# PIPELINE ENTRY POINT
# =========================================================

def run_prediction_demo(image_path):
    """
    Quick demo for single prediction.
    """

    model = load_trained_model()

    predictor = Predictor(model)

    predictor.predict_single(image_path)

    predictor.predict_top_k(image_path)