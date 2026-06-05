"""End-to-end command-line training pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .constants import ARTIFACTS_DIR, CLASS_NAMES
from .data import build_gtsrb_datasets
from .evaluation import evaluate_predictions, save_json
from .models import build_simple_cnn, build_transfer_model, unfreeze_for_fine_tuning


def callbacks(name: str) -> list[tf.keras.callbacks.Callback]:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=2, factor=0.3, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            ARTIFACTS_DIR / f"{name}.keras",
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]


def train(dataset_root: Path, epochs: int, batch_size: int) -> None:
    train_ds, val_ds, test_ds = build_gtsrb_datasets(dataset_root, batch_size=batch_size)

    baseline = build_simple_cnn()
    baseline.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks("simple_cnn"))

    transfer, backbone = build_transfer_model()
    transfer.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks("transfer_frozen"))
    transfer = unfreeze_for_fine_tuning(transfer, backbone)
    history = transfer.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(3, epochs // 2),
        callbacks=callbacks("gtsrb_best"),
    )

    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = transfer.predict(test_ds)
    report, matrix = evaluate_predictions(y_true, probabilities, CLASS_NAMES)
    metrics = {
        "model": "EfficientNetB0 fine-tuné",
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "best_val_accuracy": max(history.history["val_accuracy"]),
    }
    save_json(metrics, ARTIFACTS_DIR / "metrics.json")
    save_json(report, ARTIFACTS_DIR / "classification_report.json")
    np.save(ARTIFACTS_DIR / "confusion_matrix.npy", matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RoadSign AI on GTSRB.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    train(args.dataset_root, args.epochs, args.batch_size)
