"""Evaluation helpers shared by notebook and training script."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_predictions(
    y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]
) -> tuple[dict, np.ndarray]:
    """Return a serializable classification report and confusion matrix."""
    y_pred = probabilities.argmax(axis=1)
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return report, confusion_matrix(y_true, y_pred, labels=labels)


def save_json(payload: dict, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

