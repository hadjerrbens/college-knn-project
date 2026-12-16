# Project 3: k-NN Classification (Private vs Public colleges)
# Students: <NAME_A> and <NAME_B>
# File: data_preprocessing.py
# Owner: Partner A
# Role: loading, encoding, splitting and scaling the data (Part A).

import numpy as np
import pandas as pd


def load_data(path):
    """Load College_Data.csv with pandas and return the DataFrame.

    Use a path relative to the project folder so the code runs on any machine.
    """
    # TODO
    pass


def build_numeric_dataframe(df):
    """Drop 'Name', convert Private to 1/0.

    Returns:
        df_features: DataFrame with the 17 numeric feature columns
        y: the label (Private as 1/0)
    """
    # TODO
    pass


def train_test_split_manual(X, y, test_size, seed):
    """Shuffle rows with a fixed seed, then split into train and test.

    Must NOT use sklearn's train_test_split.
    Returns: X_train, X_test, y_train, y_test
    """
    # TODO
    pass


def min_max_scale(X_train, X_test):
    """Min-max scale both sets using the min and max of the TRAINING set only.

    Think about: what if a column has max == min (division by zero)?
    Returns: X_train_scaled, X_test_scaled
    """
    # TODO
    pass
