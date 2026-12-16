# Project 3: k-NN Classification
# Students: <NAME_A> and <NAME_B>
# File: test_knn.py
# Small hand-made checks for each function. Run from the project root:
#       python tests/test_knn.py

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knn import *
from evaluation import *
from data_preprocessing import *

# Example from the project PDF (hours studied, hours slept).
# New student = (5, 7). Students A..E:
X_example = np.array([
    [2, 6],  # A  Fail
    [6, 7],  # B  Pass
    [7, 5],  # C  Pass
    [1, 8],  # D  Fail
    [5, 4],  # E  Fail
])
y_example = np.array([0, 1, 1, 0, 0])  # 1 = Pass, 0 = Fail
new_point = np.array([5, 7])


def test_euclidean_distance():
    # TODO: distance between (5,7) and C (7,5) should be about 2.83
    pass


def test_predictions_example():
    # TODO: expected from the PDF: k=1 -> Pass, k=3 -> Pass, k=5 -> Fail
    pass


def test_accuracy_and_confusion_matrix():
    # TODO: build a tiny y_true / y_pred pair you can verify by hand
    pass


def test_scaling_uses_train_only():
    # TODO: check train is in [0,1] and that test used the TRAIN min/max
    pass


if __name__ == "__main__":
    test_euclidean_distance()
    test_predictions_example()
    test_accuracy_and_confusion_matrix()
    test_scaling_uses_train_only()
    print("All tests ran.")
