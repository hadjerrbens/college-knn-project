# Role: the k-NN core,(Part B).
import numpy as np

def euclidean_distance(a, b):
    """Euclidean distance between two points a and b (1D arr)"""
    d = np.sqrt(np.sum((a-b)**2))
    return d


def compute_distances(point, X_train):
    """Distance from one point to every row of X_train"""
    dis = []  # the list that will hold the distences
    for x in X_train:
        d = euclidean_distance(x,point) # calculate the euclidean dis
        dis.append(d) # add it to dis list
    dist = np.array(dis) 
    return dist


def get_neighbors(point, X_train, y_train, k):
    """Return the labels of the k nearest training points"""
    
    dis = compute_distances(point,X_train)
    sort = np.argsort(dis) # sort because we need the index of smallest distances
    nearIndex = sort[:k] # nearest index

    nearLabel = y_train[nearIndex] # nearestt label
    return nearLabel


def majority_vote(labels):
    """Return the most frequent label.
       in case of a tie rule ,the closest neighbor is the chosen one
    """
    # clear message to make the bug easy to find and fix (without this it will return none)
    if len(labels) == 0:
        raise ValueError("function received an empty list of labels")

    counter = {} # a dict to count the apearence of each label
    for each in labels:
        if each in counter:
            counter[each]+=1
        else:
            counter[each]=1
    maxy= max(counter.values()) # highest number of votes

    for each in labels: # nearest first, fro the tie rule
        if counter[each] == maxy:
            return each            

    

def predict_one(point, X_train, y_train, k):
    """Predict the class of a single point."""
   # it follows the path find closest nighbors -> choose the repeated appearnce 
    return majority_vote(get_neighbors(point,X_train,y_train,k))



def predict(X_test, X_train, y_train, k):
    """Predict the class of every test point. Returns a 1D array."""
    predictions = []
    for each in X_test: #loop thro the given array
        p = predict_one(each,X_train,y_train,k) # store every one predict
        predictions.append(p) # add it to the list
        
    return  np.array(predictions) # return a 1D array


# Extra class : just a wrapper with fit/predict that reuses our predict()
#a small wrapper class that stores k and the training data,
#so we can call fit then predict like sklearn
class KNNClassifier:

    def __init__(self, k):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test):
        return predict(X_test, self.X_train, self.y_train, self.k)
