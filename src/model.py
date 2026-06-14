import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

import config


# =========================================================
# CONV BLOCK (REUSABLE COMPONENT)
# =========================================================

def conv_block(x, filters, kernel_size=(3, 3), activation="relu", use_batchnorm=True):
    """
    A reusable convolution block:
    Conv -> (BatchNorm) -> ReLU
    """

    x = layers.Conv2D(
        filters,
        kernel_size,
        padding="same",
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)

    if use_batchnorm:
        x = layers.BatchNormalization()(x)

    x = layers.Activation(activation)(x)

    return x


# =========================================================
# RESIDUAL BLOCK (LIGHTWEIGHT VERSION)
# =========================================================

def residual_block(x, filters):
    """
    Simple residual block (not full ResNet, but inspired).
    """

    shortcut = x

    x = conv_block(x, filters)
    x = conv_block(x, filters)

    # Match dimensions if needed
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), padding="same")(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)

    return x


# =========================================================
# MODEL 1: BASIC CNN (BASELINE)
# =========================================================

def build_basic_cnn():
    """
    Simple CNN model for baseline comparison.
    """

    inputs = layers.Input(shape=(32, 32, 3))

    x = conv_block(inputs, 32)
    x = layers.MaxPooling2D()(x)

    x = conv_block(x, 64)
    x = layers.MaxPooling2D()(x)

    x = conv_block(x, 128)
    x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="Basic_CNN")

    return model


# =========================================================
# MODEL 2: DEEP CNN (IMPROVED VERSION)
# =========================================================

def build_deep_cnn():
    """
    Deeper CNN with more feature extraction power.
    """

    inputs = layers.Input(shape=(32, 32, 3))

    # Block 1
    x = conv_block(inputs, 32)
    x = conv_block(x, 32)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = conv_block(x, 64)
    x = conv_block(x, 64)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.30)(x)

    # Block 3
    x = conv_block(x, 128)
    x = conv_block(x, 128)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.40)(x)

    # Block 4 (extra depth)
    x = conv_block(x, 256)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.40)(x)

    # Classifier
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="Deep_CNN")

    return model


# =========================================================
# MODEL 3: RESIDUAL CNN (ADVANCED)
# =========================================================

def build_residual_cnn():
    """
    Lightweight ResNet-style CNN.
    """

    inputs = layers.Input(shape=(32, 32, 3))

    # Initial layer
    x = conv_block(inputs, 32)

    # Residual stacks
    x = residual_block(x, 32)
    x = layers.MaxPooling2D()(x)

    x = residual_block(x, 64)
    x = layers.MaxPooling2D()(x)

    x = residual_block(x, 128)
    x = layers.MaxPooling2D()(x)

    x = residual_block(x, 256)
    x = layers.GlobalAveragePooling2D()(x)

    # Dense head
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="Residual_CNN")

    return model


# =========================================================
# MODEL SELECTOR (FACTORY PATTERN)
# =========================================================

def build_model(model_type="deep"):
    """
    Select model architecture dynamically.
    """

    print(f"[MODEL] Building model type: {model_type}")

    if model_type == "basic":
        model = build_basic_cnn()

    elif model_type == "deep":
        model = build_deep_cnn()

    elif model_type == "residual":
        model = build_residual_cnn()

    else:
        raise ValueError("Invalid model type selected")

    return model


# =========================================================
# COMPILATION STRATEGY
# =========================================================

def compile_model(model, lr=config.LEARNING_RATE):
    """
    Compiles model with optimizer, loss, metrics.
    """

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("[MODEL] Compilation complete")

    return model


# =========================================================
# MODEL SUMMARY LOGGER
# =========================================================

def print_model_summary(model):
    """
    Prints architecture summary cleanly.
    """

    print("\n========== MODEL SUMMARY ==========")
    model.summary()
    print("===================================\n")


# =========================================================
# PARAMETER COUNT ANALYSIS
# =========================================================

def model_analysis(model):
    """
    Prints total parameters and trainable parameters.
    """

    total_params = model.count_params()

    trainable_params = sum(
        [tf.size(w).numpy() for w in model.trainable_weights]
    )

    non_trainable_params = sum(
        [tf.size(w).numpy() for w in model.non_trainable_weights]
    )

    print("\n========== MODEL ANALYSIS ==========")
    print(f"Total Parameters: {total_params}")
    print(f"Trainable Parameters: {trainable_params}")
    print(f"Non-Trainable Parameters: {non_trainable_params}")
    print("====================================\n")


# =========================================================
# MODEL BUILDER PIPELINE
# =========================================================

def get_model(model_type="deep", lr=config.LEARNING_RATE):
    """
    Full model creation pipeline.
    """

    model = build_model(model_type=model_type)
    model = compile_model(model, lr=lr)

    print_model_summary(model)
    model_analysis(model)

    return model