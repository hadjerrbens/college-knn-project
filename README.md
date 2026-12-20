# College k-NN Project

k-NN classifier written from scratch to predict whether a college is private or public (college_Data.csv)
PA -- Bensaid hadjer & Dellali fatima

## Structure

college-knn-project/
├── Dataset/College_Data.csv     <- our working dataset
├── src/
│   ├── data_preprocessing.py    loading, encoding, splitting, scaling   
│   ├── knn.py                   manual kNN functions                  
│   ├── evaluation.py            Accuracy, confusion matrix, validation 
│   └── main.py                  runs the complete workflow
├── results/                     accuracy_vs_k.png, confusion_matrix.png
├── requirements.txt
└── README.md
```

## Run

```
pip install -r requirements.txt
python tests/test_knn.py
python src/main.py
```

## Rules
- No sklearn.neighbors, train_test_split, MinMaxScaler, accuracy_score.
- Fixed random seed (see `SEED` in `src/main.py`).
- Tie rule: <describe it here once chosen>
- Best k: <fill in after Part D>
