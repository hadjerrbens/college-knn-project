#metrics and choosing k on validation data(Parts C and D)

import numpy as np
import pandas as pd
from knn import predict

# from knn import predict   # uncomment when you need it


def accuracy(y_true, y_pred):
    #calculate the accuracy of the predictions tp+tn/(tp+tn+fp+fn)
    acc=np.sum(y_true==y_pred)/len(y_true)
    return acc


def confusion_matrix(y_true, y_pred):
    #matrix of confusion ( class 1 is private, class 0 is public)
    tp=np.sum((y_true==1) & (y_pred==1)) #private college correctly classified as private
    tn=np.sum((y_true==0) & (y_pred==0)) #public college correctly classified as public
    fp=np.sum((y_true==0) & (y_pred==1)) #public college incorrectly classified as private
    fn=np.sum((y_true==1) & (y_pred==0)) #private college incorrectly classified as public
    cm=np.array([[tn, fp], [fn, tp]])
    return cm


def precision_recall(cm):
    #helper function to calculate the reczll and precision from the conffusio matrix
    if (cm[1,1]+cm[0,1])==0:    #to avoid division by zero if there are no predicted positives
        precision=0
    else:
        precision=cm[1,1]/(cm[1,1]+cm[0,1]) #tp/(tp+fp)
    if (cm[1,1]+cm[1,0])==0:  #same here
        recall=0
    else:
        recall=cm[1,1]/(cm[1,1]+cm[1,0]) #tp/(tp+fn)
    return precision, recall
    

def majority_baseline(y_train, y_test):
    #helper function to calculate the baseline acc to compare with knn acc
    majority_class = int(np.mean(y_train) > 0.5) #if the mean of y_train is greater than 0.5 ,the majority class is 1 otherwise its 0
    y_pred_baseline = np.full_like(y_test, majority_class) #creates an array of the same shape as y_test filled with the majority class
    baseline_accuracy = accuracy(y_test, y_pred_baseline)
    return baseline_accuracy
    


def evaluate_k_values(X_tr, y_tr, X_val, y_val, k_values):
    #clculate for each k value the accuracy of the model on the validation set and return a list of accuracies
    accuracies=[]
    for k in k_values:
        pred=predict(X_val,X_tr,y_tr,k) #predict the labels of the validation set using the training set and k
        acc=accuracy(y_val,pred) #calculate the accuracy of the predictions
        accuracies.append(acc) 
    return accuracies

    
