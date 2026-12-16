# Project 3: k-NN Classification (Private vs Public colleges)
# Students: <NAME_A> and <NAME_B>
# File: main.py
# Role: runs the complete workflow. Run from the project root:
#       python src/main.py

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preprocessing import *
from knn import *
from evaluation import *

SEED = 42  # fixed seed: mention it in the report
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "Dataset", "College_Data.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    # ---------- Part A: prepare the data ----------
    # TODO 1. load and explore (first 10 rows, describe, private/public counts)
    # TODO 2. build numeric dataframe (drop Name, Private -> 1/0)
    # TODO 3. manual 80/20 split with seed
    # TODO 4. min-max scaling (train min/max only), convert to NumPy

    # ---------- Part C: k-NN with k = 5 ----------
    # TODO accuracy, confusion matrix, precision and recall (class 1)
    # TODO first 10 test colleges: predicted vs true
    # TODO baseline (majority class) and comparison

    # ---------- Part D: choose k on validation data ----------
    # TODO split X_train again 80/20 (train / validation)
    # TODO evaluate_k_values for k = 1, 3, 5, ..., 21
    # TODO plot validation accuracy vs k -> results/accuracy_vs_k.png
    # TODO retrain with best k on the full X_train, final test evaluation
    pass


if __name__ == "__main__":
    main()
