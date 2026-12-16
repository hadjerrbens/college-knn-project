# Project 3: k-NN Classification (Private vs Public colleges)
# Students: <NAME_A> and <NAME_B>
# File: evaluation.py
# Owner: Partner A
# Role: metrics and choosing k on validation data (Parts C and D).

import numpy as np

# from knn import predict   # uncomment when you need it


def accuracy(y_true, y_pred):
    """Share of correct predictions."""
    # TODO
    pass


def confusion_matrix(y_true, y_pred):
    """2x2 table of true vs predicted classes.

    Decide and document the layout (which axis is true, which is predicted,
    and which index is class 1).
    """
    # TODO
    pass


def precision_recall(cm):
    """Precision and recall for the class Private = 1, computed from the
    confusion matrix cm. Helper function: describe it in the report."""
    # TODO
    pass


def majority_baseline(y_train, y_test):
    """Accuracy of always predicting the majority class of the training set.
    Helper function: describe it in the report."""
    # TODO
    pass


def evaluate_k_values(X_tr, y_tr, X_val, y_val, k_values):
    """Return the validation accuracy of each k in k_values.

    Never touch the test set here.
    """
    # TODO
    pass
