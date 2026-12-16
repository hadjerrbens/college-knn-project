# Project 3: k-NN Classification (Private vs Public colleges)
# Students: <NAME_A> and <NAME_B>
# File: knn.py
# Owner: Partner B
# Role: the k-NN core, written manually (Part B).
# No sklearn.neighbors or similar ready-made functions allowed.

import numpy as np


def euclidean_distance(a, b):
    """Euclidean distance between two points a and b (1D arrays)."""
    # TODO
    pass


def compute_distances(point, X_train):
    """Distance from one point to every row of X_train.

    Returns: 1D array of length len(X_train).
    Hint: look up NumPy broadcasting to avoid a Python loop.
    """
    # TODO
    pass


def get_neighbors(point, X_train, y_train, k):
    """Return the labels of the k nearest training points.

    Hint: np.argsort on the distances.
    """
    # TODO
    pass


def majority_vote(labels):
    """Return the most frequent label.

    TIE RULE: define it here and document it (also in the report).
    Example idea: the label of the closest neighbor wins.
    """
    # TODO
    pass


def predict_one(point, X_train, y_train, k):
    """Predict the class of a single point."""
    # TODO
    pass


def predict(X_test, X_train, y_train, k):
    """Predict the class of every test point. Returns a 1D array."""
    # TODO
    pass
