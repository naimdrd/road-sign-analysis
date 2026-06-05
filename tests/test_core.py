import numpy as np

from src.constants import CLASS_NAMES, NUM_CLASSES
from src.evaluation import evaluate_predictions


def test_class_catalog_is_complete_and_unique():
    assert len(CLASS_NAMES) == NUM_CLASSES == 43
    assert len(set(CLASS_NAMES)) == NUM_CLASSES


def test_evaluation_returns_expected_shapes():
    y_true = np.array([0, 1, 2])
    probabilities = np.eye(NUM_CLASSES)[y_true]

    report, matrix = evaluate_predictions(y_true, probabilities, CLASS_NAMES)

    assert report["accuracy"] == 1.0
    assert matrix.shape == (NUM_CLASSES, NUM_CLASSES)
    assert matrix.trace() == 3

