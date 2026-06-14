import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import random
import os

import config


# =========================================================
# SPEED CONFIG 
# =========================================================

TRAIN_LIMIT = 5000
TEST_LIMIT = 1000


# =========================================================
# DATA LOADER CLASS
# =========================================================

class CIFAR10DataLoader:

    def __init__(self):
        self.class_names = config.CLASS_NAMES

        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None

        self.input_shape = (
            config.IMG_HEIGHT,
            config.IMG_WIDTH,
            config.IMG_CHANNELS
        )

        print("[DATA LOADER] Initialized CIFAR-10 Data Loader")


    # =====================================================
    # LOAD DATASET (FIXED: REDUCED + BALANCED)
    # =====================================================

    def load_raw_data(self):
        """
        Loads CIFAR-10 dataset and applies SPEED MODE sampling.
        """

        print("[DATA LOADER] Loading CIFAR-10 dataset...")

        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

        print("[DATA LOADER] Full dataset loaded")
        print(f"  Original Train shape: {x_train.shape}")
        print(f"  Original Test shape: {x_test.shape}")

        # =====================================================
        # SPEED MODE SAMPLING (IMPORTANT FIX)
        # =====================================================

        print("[DATA LOADER] Applying SPEED MODE sampling...")

        train_indices = np.random.choice(len(x_train), TRAIN_LIMIT, replace=False)
        test_indices = np.random.choice(len(x_test), TEST_LIMIT, replace=False)

        x_train = x_train[train_indices]
        y_train = y_train[train_indices]

        x_test = x_test[test_indices]
        y_test = y_test[test_indices]

        print("[DATA LOADER] Reduced dataset applied")
        print(f"  New Train shape: {x_train.shape}")
        print(f"  New Test shape: {x_test.shape}")

        self.x_train, self.y_train = x_train, y_train
        self.x_test, self.y_test = x_test, y_test

        return self


    # =====================================================
    # DATA INSPECTION
    # =====================================================

    def inspect_data(self):

        print("\n========== DATA INSPECTION ==========")

        print(f"Training samples: {len(self.x_train)}")
        print(f"Test samples: {len(self.x_test)}")

        labels = self.y_train.reshape(-1)

        unique, counts = np.unique(labels, return_counts=True)

        print("\nClass distribution (training set):")

        for cls, count in zip(unique, counts):
            cls = int(cls)
            print(f"  Class {cls} ({self.class_names[cls]}): {count}")

        print("=====================================\n")

        return self


    # =====================================================
    # NORMALIZATION
    # =====================================================

    def normalize_standard(self):

        print("[DATA LOADER] Applying standard normalization...")

        self.x_train = self.x_train.astype("float32") / 255.0
        self.x_test = self.x_test.astype("float32") / 255.0

        return self


    def normalize_mean_std(self):

        print("[DATA LOADER] Applying mean-std normalization...")

        mean = np.mean(self.x_train, axis=(0, 1, 2))
        std = np.std(self.x_train, axis=(0, 1, 2)) + 1e-7

        self.x_train = (self.x_train - mean) / std
        self.x_test = (self.x_test - mean) / std

        return self


    # =====================================================
    # ONE HOT ENCODING
    # =====================================================

    def one_hot_encode_labels(self):

        print("[DATA LOADER] One-hot encoding labels...")

        self.y_train = tf.keras.utils.to_categorical(
            self.y_train, num_classes=config.NUM_CLASSES
        )

        self.y_test = tf.keras.utils.to_categorical(
            self.y_test, num_classes=config.NUM_CLASSES
        )

        return self


    # =====================================================
    # AUGMENTATION
    # =====================================================

    def get_augmentation_pipeline(self):

        print("[DATA LOADER] Creating augmentation pipeline...")

        return tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode="nearest"
        )


    # =====================================================
    # VISUALIZATION (UNCHANGED)
    # =====================================================

    def visualize_samples(self, num_samples=25):

        print("[DATA LOADER] Generating sample visualization...")

        plt.figure(figsize=(10, 10))

        for i in range(num_samples):
            idx = random.randint(0, len(self.x_train) - 1)

            image = self.x_train[idx]
            label = self.y_train[idx]

            class_id = int(label[0]) if isinstance(label, np.ndarray) else int(label)

            plt.subplot(5, 5, i + 1)
            plt.imshow(image)
            plt.title(self.class_names[class_id], fontsize=8)
            plt.axis("off")

        save_path = os.path.join(config.PLOTS_DIR, "dataset_samples.png")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"[DATA LOADER] Saved at {save_path}")

        return self


    # =====================================================
    # BATCH PREVIEW
    # =====================================================

    def preview_batch(self, batch_size=16):

        print("[DATA LOADER] Previewing batch samples...")

        indices = np.random.choice(len(self.x_train), batch_size)

        batch_images = self.x_train[indices]
        batch_labels = self.y_train[indices]

        plt.figure(figsize=(8, 8))

        for i in range(batch_size):
            plt.subplot(4, 4, i + 1)
            plt.imshow(batch_images[i])

            label = batch_labels[i]
            class_id = int(label[0]) if isinstance(label, np.ndarray) else int(label)

            plt.title(self.class_names[class_id], fontsize=8)
            plt.axis("off")

        save_path = os.path.join(config.PLOTS_DIR, "batch_preview.png")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"[DATA LOADER] Saved at {save_path}")

        return self


    # =====================================================
    # GET DATA
    # =====================================================

    def get_data(self):

        print("[DATA LOADER] Returning processed dataset")

        return self.x_train, self.x_test, self.y_train, self.y_test


# =========================================================
# PIPELINE WRAPPER
# =========================================================

def load_and_prepare_data(augmentation=False):

    loader = CIFAR10DataLoader()

    loader.load_raw_data()
    loader.inspect_data()
    loader.normalize_standard()
    loader.one_hot_encode_labels()
    loader.visualize_samples()
    loader.preview_batch()

    datagen = loader.get_augmentation_pipeline() if augmentation else None

    x_train, x_test, y_train, y_test = loader.get_data()

    print("[DATA LOADER] Pipeline completed successfully")

    return x_train, x_test, y_train, y_test, datagen