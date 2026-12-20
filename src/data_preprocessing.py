#loading,encoding,splitting and scaling the data(Part A)

import numpy as np
import pandas as pd



def load_data(path):
    #load the CSV file into a dataframe
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found: {path}")
       

def explore_data(df):
    #print basic info about the dataframe
    print("first 10 rows of the dataset:")
    print(df.head(10))
    print("\nshape of the dataset:")
    print(df.shape)
    print("\ninfo of the dataset:")
    df.info()
    print("\nvalue counts of the 'Private' column:")
    print(df['Private'].value_counts())
    print("\ndescription of the dataset:")
    print(df.describe())
    print("\nnumber of missing values in each column:")
    print(df.isna().sum())
 

def build_numeric_dataframe(df):
    #drop name column and encode private as 1/0
    df=df.drop(columns=['Name'])   #drop returns a new dataframe doesn't modify the original one
    df['Private']=df['Private'].map({'Yes':1,'No':0})
    y=df['Private']
    df_features=df.drop(columns=['Private'])
    
    return df_features, y  #returns the features and the target variablle as objects


def train_test_split_manual(X, y, test_size, seed):
    #shuffle rows with a fixed seed, then split into train and test sets
    index=np.random.default_rng(seed).permutation(len(X)) #creates a random permutation of the indices of the dataset
    n_test=int(len(X)*test_size)
    test_index=index[:n_test]
    train_index=index[n_test:]

    X_train=X[train_index]
    X_test=X[test_index]
    y_train=y[train_index]
    y_test=y[test_index]

    return X_train, X_test, y_train, y_test


def min_max_scale(X_train, X_test):
    #minmax scale both sets using the min and max of the training set
    #zero range columns are replaced with 1 to avoid division by zero
      
      X_train_min=X_train.min(axis=0) #min of each column
      X_train_max=X_train.max(axis=0) #max of each column
      
      X_range=X_train_max-X_train_min
      zero_range=(X_range == 0)
      
      X_range[zero_range] = 1 #replace 0 with 1 to avoid division by zero
      
      X_train_scl=(X_train-X_train_min)/X_range
      X_test_scl=(X_test-X_train_min)/X_range #using the min and max of the training set to scale the test set (prevent data leakage)
      return X_train_scl, X_test_scl
   