# Small hand-made checks for each function. Run from the project root:
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from src.knn import *
from src.evaluation import *
from src.data_preprocessing import *

# Example from the project PDF (hours studied, hours slept)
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
  dis = euclidean_distance()
  expect = np.sqrt(8)
  #check condition if it fails it raise asserError
  #0.01 to respect maximum difference we allow between them
  assert abs(dis - expect) < 0.01



def test_predictions_example():
    # k = 1 , should predict pass
    prediction1 = predict_one(new_point, X_example, y_example, 1)
    # k = 3 , also should predict pass
    prediction3 = predict_one(new_point, X_example, y_example, 3)
    # k = 5 , this one should show fail
    prediction5 = predict_one(new_point, X_example, y_example, 5)

    assert prediction1 == 1 
    assert prediction3 == 1
    assert prediction5 == 0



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
    print("All tests ran.everything work fine!!")
