import os
import time
import json
import numpy as np
import tensorflow as tf

import config

from src.data_loader import load_and_prepare_data
from src.model import get_model
from src import utils


# =========================================================
# GLOBAL TRAINING STATE TRACKER
# =========================================================

class TrainingState:
    """
    Stores metadata about training session.
    """

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.history = None
        self.model = None

        self.metrics_log = {}

    def start(self):
        self.start_time = time.time()

    def end(self):
        self.end_time = time.time()

    def duration(self):
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None


# =========================================================
# CALLBACK BUILDER (FIXED + STABLE)
# =========================================================

def build_callbacks():
    """
    Creates a robust callback system (TensorBoard-safe).
    """

    callbacks = []

    # -----------------------------
    # Ensure model directory exists
    # -----------------------------
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    # -----------------------------
    # Model Checkpointing
    # -----------------------------
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=config.MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )

    callbacks.append(checkpoint)

    # -----------------------------
    # Early Stopping
    # -----------------------------
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=7,
        restore_best_weights=True,
        verbose=1
    )

    callbacks.append(early_stop)

    # -----------------------------
    # Reduce LR
    # -----------------------------
    lr_reduce = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    )

    callbacks.append(lr_reduce)

    # -----------------------------
    # TensorBoard (FIXED SAFE VERSION)
    # -----------------------------
    log_dir = os.path.join(
        config.OUTPUT_DIR,
        "logs",
        time.strftime("%Y%m%d-%H%M%S")
    )

    os.makedirs(log_dir, exist_ok=True)

    tensorboard = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir,
        histogram_freq=0,   # IMPORTANT FIX: prevents graph/summary issues
        write_graph=True,
        update_freq="epoch"
    )

    callbacks.append(tensorboard)

    return callbacks


# =========================================================
# DATA PIPELINE
# =========================================================

def prepare_data():
    """
    Loads dataset and returns processed arrays.
    """

    print("\n[TRAIN] Loading dataset pipeline...\n")

    x_train, x_test, y_train, y_test, datagen = load_and_prepare_data()

    print("[TRAIN] Dataset ready")

    return x_train, x_test, y_train, y_test, datagen


# =========================================================
# MODEL TRAINING CORE
# =========================================================

def train_model(model_type="deep", use_augmentation=False):
    """
    Full training pipeline execution.
    """

    state = TrainingState()
    state.start()

    print("\n========== TRAINING PIPELINE STARTED ==========\n")

    # -------------------------------------
    # Load Data
    # -------------------------------------
    x_train, x_test, y_train, y_test, datagen = prepare_data()

    # -------------------------------------
    # Build Model
    # -------------------------------------
    model = get_model(model_type=model_type)

    # -------------------------------------
    # Callbacks
    # -------------------------------------
    callbacks = build_callbacks()

    # -------------------------------------
    # Training Info
    # -------------------------------------
    print(f"[TRAIN] Model Type: {model_type}")
    print(f"[TRAIN] Augmentation: {use_augmentation}")

    # -------------------------------------
    # Training Execution
    # -------------------------------------

    try:

        if use_augmentation and datagen is not None:
            print("[TRAIN] Using data augmentation pipeline")

            datagen.fit(x_train)

            history = model.fit(
                datagen.flow(x_train, y_train, batch_size=config.BATCH_SIZE),
                validation_data=(x_test, y_test),
                epochs=config.EPOCHS,
                callbacks=callbacks,
                verbose=1
            )

        else:
            print("[TRAIN] Using standard training pipeline")

            history = model.fit(
                x_train,
                y_train,
                validation_data=(x_test, y_test),
                epochs=config.EPOCHS,
                batch_size=config.BATCH_SIZE,
                callbacks=callbacks,
                verbose=1
            )

    except Exception as e:
        print("\n[TRAIN ERROR] Training failed:")
        print(str(e))
        raise

    # -------------------------------------
    # Store State
    # -------------------------------------
    state.model = model
    state.history = history

    state.end()

    print("\n========== TRAINING COMPLETE ==========\n")
    print(f"Total Time: {state.duration():.2f} seconds")

    return state


# =========================================================
# HISTORY SAVING (FIXED SAFE JSON)
# =========================================================

def save_history(history):
    """
    Saves training history as JSON file safely.
    """

    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")

    history_dict = {}

    for k, v in history.history.items():
        history_dict[k] = [float(x) for x in v]

    with open(history_path, "w") as f:
        json.dump(history_dict, f, indent=4)

    print(f"[TRAIN] History saved at {history_path}")


# =========================================================
# FINAL MODEL SAVER
# =========================================================

def save_final_model(model):
    """
    Ensures final model persistence.
    """

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    model.save(config.MODEL_PATH)

    print(f"[TRAIN] Model saved at {config.MODEL_PATH}")


# =========================================================
# TRAINING WRAPPER
# =========================================================

def run_training(model_type="deep", use_augmentation=False):
    """
    Entry point for training.
    """

    state = train_model(
        model_type=model_type,
        use_augmentation=use_augmentation
    )

    model = state.model
    history = state.history

    # Save artifacts
    save_final_model(model)
    save_history(history)

    # Generate plots
    utils.plot_training_history(history)

    print("\n========== PIPELINE FINISHED ==========\n")
    print("Model trained, saved, and logged successfully.")

    return model, history


# =========================================================
# MAIN EXECUTION
# =========================================================

if __name__ == "__main__":
    run_training(
        model_type="deep",
        use_augmentation=True
    )