import os
import sys
import json
import time
import argparse
import platform
import tensorflow as tf

import config

from src.train import run_training
from src.evaluate import evaluate_model
from src.predict import run_prediction_demo, load_trained_model


# =========================================================
# SYSTEM UTILITIES
# =========================================================

def print_banner():
    """
    Project banner for execution clarity.
    """

    print("\n" + "=" * 60)
    print("        CNN IMAGE CLASSIFIER - FULL PIPELINE")
    print("=" * 60 + "\n")


def check_gpu():
    """
    Detects GPU availability.
    """

    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        print(f"[SYSTEM] GPU detected: {len(gpus)} device(s)")
    else:
        print("[SYSTEM] WARNING: No GPU detected. Running on CPU.")

    return gpus


def system_info():
    """
    Prints system environment details.
    """

    print("\n========== SYSTEM INFO ==========")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")
    print(f"TensorFlow: {tf.__version__}")
    print("=================================\n")


def ensure_directories():
    """
    Ensures required folders exist.
    """

    folders = [
        config.OUTPUT_DIR,
        config.MODEL_DIR,
        config.PLOTS_DIR
    ]

    for folder in folders:
        os.makedirs(folder, exist_ok=True)

    print("[SYSTEM] Output directories verified")


def dump_config():
    """
    Saves config snapshot for reproducibility.
    """

    config_dump = {
        "IMG_HEIGHT": config.IMG_HEIGHT,
        "IMG_WIDTH": config.IMG_WIDTH,
        "BATCH_SIZE": config.BATCH_SIZE,
        "EPOCHS": config.EPOCHS,
        "NUM_CLASSES": config.NUM_CLASSES,
        "MODEL_PATH": config.MODEL_PATH
    }

    path = os.path.join(config.OUTPUT_DIR, "config_dump.json")

    with open(path, "w") as f:
        json.dump(config_dump, f, indent=4)

    print(f"[SYSTEM] Config snapshot saved at {path}")


# =========================================================
# ARGUMENT PARSER
# =========================================================

def get_args():
    """
    CLI argument handler.
    """

    parser = argparse.ArgumentParser(
        description="Advanced CNN Image Classification Pipeline"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "predict", "full", "benchmark"],
        help="Execution mode"
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="deep",
        choices=["basic", "deep", "residual"],
        help="Model architecture"
    )

    parser.add_argument(
        "--image_path",
        type=str,
        default=None,
        help="Path for prediction"
    )

    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        help="Enable data augmentation"
    )

    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run pipeline without training (debug mode)"
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run performance benchmark"
    )

    return parser.parse_args()


# =========================================================
# TRAINING PIPELINE
# =========================================================

def train_pipeline(args):
    """
    Handles training workflow.
    """

    print("\n[PIPELINE] TRAINING STARTED\n")

    start = time.time()

    model, history = run_training(
        model_type=args.model_type,
        use_augmentation=args.use_augmentation
    )

    end = time.time()

    print(f"[PIPELINE] Training completed in {end - start:.2f} seconds")

    return model


# =========================================================
# EVALUATION PIPELINE
# =========================================================

def eval_pipeline(model):
    """
    Handles evaluation workflow.
    """

    print("\n[PIPELINE] EVALUATION STARTED\n")

    evaluate_model(model)


# =========================================================
# PREDICTION PIPELINE
# =========================================================

def predict_pipeline(args):
    """
    Handles prediction workflow.
    """

    print("\n[PIPELINE] PREDICTION STARTED\n")

    if not args.image_path:
        raise ValueError("Image path required for prediction mode")

    run_prediction_demo(args.image_path)


# =========================================================
# FULL PIPELINE
# =========================================================

def full_pipeline(args):
    """
    Executes train → eval → predict sequence.
    """

    print("\n[PIPELINE] FULL PIPELINE STARTED\n")

    model, _ = run_training(
        model_type=args.model_type,
        use_augmentation=args.use_augmentation
    )

    evaluate_model(model)

    if args.image_path:
        run_prediction_demo(args.image_path)


# =========================================================
# BENCHMARK MODE
# =========================================================

def benchmark_pipeline():
    """
    Simple benchmark simulation (training overhead test).
    """

    print("\n[PIPELINE] BENCHMARK MODE\n")

    start = time.time()

    # lightweight model build test
    model, _ = run_training(model_type="basic", use_augmentation=False)

    end = time.time()

    print(f"[BENCHMARK] Total pipeline time: {end - start:.2f} sec")


# =========================================================
# EXECUTION ENGINE
# =========================================================

def execute(args):
    """
    Central execution controller.
    """

    if args.dry_run:
        print("[SYSTEM] DRY RUN MODE ENABLED - Skipping training")

    if args.mode == "train":

        if not args.dry_run:
            return train_pipeline(args)

    elif args.mode == "evaluate":
        model = load_trained_model()
        eval_pipeline(model)

    elif args.mode == "predict":
        predict_pipeline(args)

    elif args.mode == "full":
        full_pipeline(args)

    elif args.mode == "benchmark":
        benchmark_pipeline()

    else:
        raise ValueError("Invalid mode selected")


# =========================================================
# MAIN FUNCTION
# =========================================================

def main():
    """
    Main entry point.
    """

    print_banner()

    system_info()

    check_gpu()

    ensure_directories()

    dump_config()

    args = get_args()

    print("\n========== RUN CONFIG ==========")
    print(f"Mode: {args.mode}")
    print(f"Model: {args.model_type}")
    print(f"Augmentation: {args.use_augmentation}")
    print(f"Dry Run: {args.dry_run}")
    print("================================\n")

    try:
        execute(args)

    except Exception as e:
        print("\n[ERROR] Pipeline failed")
        print(str(e))
        sys.exit(1)

    print("\n========== EXECUTION COMPLETE ==========\n")


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()