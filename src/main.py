# Project 3: k-NN Classification (Private vs Public colleges)
# Students: <NAME_A> and <NAME_B>
# File: main.py
# Role: runs the complete workflow. Run from the project root:
#       python src/main.py

import os

#import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preprocessing import *
from knn import *
from evaluation import *

SEED = 42  # fixed seed: mention it in the report
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "Dataset", "College_Data.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    #Part A:prepare the data
    df=load_data(DATA_PATH) #load it
    explore_data(df)
    x,y=build_numeric_dataframe(df)
    x_train, x_test, y_train, y_test = train_test_split_manual(x, y, test_size=0.2, seed=SEED) #splot 
    x_train_scl, x_test_scl = min_max_scale(x_train, x_test)



    #       Part C: k-NN with k = 5 

    # accuracy, confusion matrix, precision and recall (class 1)
    y_pred = predict(x_test_scl, x_train_scl, y_train, k=5)
    acc = accuracy(y_test, y_pred)
    print(f"Accuracy on test set with k = 5: {acc}")

    confusion = confusion_matrix(y_test, y_pred)
    precision, recall  = precision_recall(confusion)
    print(f"Confusion Matrix:\n{confusion}")
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}")

    #  first 10 test colleges: predicted vs true
    for i in range(10):
        print(f"College {i}: Predicted: {y_pred[i]}, True: {y_test[i]}")

    #  baseline (majority class) and comparison
    base = majority_baseline(y_train, y_test)
    print(f"Baseline accuracy (majority class): {base:.2f}")

    # compare with k-NN accuracy
    c = (acc - base)*100
    print(f"Improvement over baseline: {c:.2f} points")

    # ---------- Part D: choose k on validation data ----------
    # TODO split X_train again 80/20 (train / validation)
    # TODO evaluate_k_values for k = 1, 3, 5, ..., 21
    # TODO plot validation accuracy vs k -> results/accuracy_vs_k.png
    # TODO retrain with best k on the full X_train, final test evaluation
    pass


if __name__ == "__main__":
    main()
