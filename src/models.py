"""CNN and transfer-learning model factories."""

from __future__ import annotations

import tensorflow as tf

from .constants import IMAGE_SIZE, NUM_CLASSES


def augmentation_layer() -> tf.keras.Sequential:
    """Realistic augmentation that preserves traffic-sign semantics."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomTranslation(0.08, 0.08),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top_3_accuracy"),
        ],
    )
    return model


def build_simple_cnn(
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = NUM_CLASSES,
) -> tf.keras.Model:
    """Create the mandatory baseline CNN."""
    inputs = tf.keras.Input(shape=input_shape)
    x = augmentation_layer()(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return compile_model(tf.keras.Model(inputs, outputs, name="simple_cnn"), 1e-3)


def build_transfer_model(
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = NUM_CLASSES,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Create an EfficientNetB0 classifier and return its frozen backbone."""
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    backbone.trainable = False
    inputs = tf.keras.Input(shape=input_shape)
    x = augmentation_layer()(inputs)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = compile_model(tf.keras.Model(inputs, outputs, name="efficientnet_b0"), 1e-3)
    return model, backbone


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    backbone: tf.keras.Model,
    trainable_tail: int = 30,
) -> tf.keras.Model:
    """Unfreeze the final backbone layers while keeping BatchNorm stable."""
    backbone.trainable = True
    for layer in backbone.layers[:-trainable_tail]:
        layer.trainable = False
    for layer in backbone.layers[-trainable_tail:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return compile_model(model, 1e-5)

