#runs the complete workflow
#bensaid hadjer - dellali fatima -G1
  
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preprocessing import *
from knn import *
from evaluation import *

SEED =42  #fixed seed
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "Dataset", "College_Data.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    #part A:prepare the data
    df=load_data(DATA_PATH)
    explore_data(df)
    x,y=build_numeric_dataframe(df)
    
    x=x.to_numpy()
    y=y.to_numpy()
    
    x_train, x_test, y_train, y_test = train_test_split_manual(x, y, test_size=0.2, seed=SEED)
    x_train_scl, x_test_scl = min_max_scale(x_train, x_test)
    
  
    
    #part C: k-NN with k=5
    # accuracy, confusion matrix, precision and recall (class 1)
    print("\nEvaluating kNN with k=5 on test set:")
    
    model = KNNClassifier(k=5)
    model.fit(x_train_scl, y_train)
    y_pred = model.predict(x_test_scl)
    acc = accuracy(y_test, y_pred)
    print(f"\nAccuracy on test set with k = 5: {acc}")
    
    confusion = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{confusion}")
    precision, recall = precision_recall(confusion)
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}")
    
    print("\n")
    
    # first 10 test colleges: predicted vs true
    print("First 10 test colleges: predicted vs true:")
    for i in range(10):
      print(f"College {i}: Predicted: {y_pred[i]}, True: {y_test[i]}")
      
    #baseline (majority class) and comparison
    base = majority_baseline(y_train, y_test)
    print(f"\nBaseline accuracy (majority class): {base:.2f}")
    # compare with k-NN accuracy
    c = (acc - base)*100
    print(f"Improvement over baseline: {c:.2f}%")


    print("\n")

    #part D:choose k on validation data
    print("Choosing k on validation data:")
    
    X_tr, X_val, y_tr, y_val = train_test_split_manual( x_train, y_train, test_size=0.2, seed=SEED)
    X_tr_scl, X_val_scl = min_max_scale(X_tr, X_val)    
    
    k_values=np.arange(1,22,2) #ood n frm 1 to 21 
    val_acc=evaluate_k_values(X_tr_scl, y_tr, X_val_scl, y_val, k_values)
    table = pd.DataFrame({"k": k_values, "accuracy": val_acc})
    print("\nvalidation Accuracy vs k:")
    print(table)
    
    best_idx=np.argmax(val_acc) #index of the best k
    best_k=k_values[best_idx]
    print(f"\nbest k on validation set:{best_k} with accuracy:{val_acc[best_idx]:.2f}")
    
    ##plot the validation accuracy vs k and save the plot
    os.makedirs(RESULTS_DIR, exist_ok=True) ##create results dir if it doesn't exist
    plt.figure(figsize=(8, 5)) 
    plt.plot(k_values, val_acc, marker="o", linewidth=2, color="#911f1fc9", label="validation accuracy") 
        
    plt.title('validation accuracy vs k')
    plt.xlabel('k values(number of neighbors)')
    plt.ylabel('validation accuracy')
    plt.xticks(k_values)
    plt.grid()
    plt.scatter(best_k, val_acc[best_idx], color="#5d0000ff", s=120, zorder=5, label="Best k")
    plt.axvline(best_k, linestyle="--", color="#5d0000ff", alpha=0.4)
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, 'accuracy_vs_k.png'))
    
    plt.show()
    plt.close()
    
    final_model = KNNClassifier(k=best_k)
    final_model.fit(x_train_scl, y_train)
    y_pred_fin = final_model.predict(x_test_scl)
    
    #evaluate the final model on the test set with the best k
    acc_fin=accuracy(y_test, y_pred_fin)
    cm_fin=confusion_matrix(y_test, y_pred_fin)
    
    #plot the confusion matrix as a heatmap 
    plt.figure(figsize=(6, 5))
    plt.imshow(cm_fin, interpolation='nearest', cmap=plt.cm.Reds)
    plt.title(f'Confusion Matrix (k={best_k})')
    plt.colorbar()
    plt.xticks([0, 1], ["Public", "Private"])
    plt.yticks([0, 1], ["Public", "Private"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    
    for i in range(2):                           # write the numbers in the squares
      for j in range(2):
          plt.text(j, i, cm_fin[i, j], ha="center", va="center")

    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'confusion_matrix_k_{best_k}.png'))
    plt.show()
    plt.close()
    
    precision_fin, recall_fin=precision_recall(cm_fin)
    print(f"final accuracy on test set with best k={best_k}: {acc_fin:.2f}")
    print(f"final precision on test set with best k={best_k}: {precision_fin:.2f}")
    print(f"final recall on test set with best k={best_k}: {recall_fin:.2f}")
    print(f"final confusion matrix on test set with best k={best_k}:\n{cm_fin}")
    
    

if __name__ == "__main__":
    main()
