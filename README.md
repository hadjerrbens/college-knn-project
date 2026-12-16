# College k-NN Project

k-NN classifier written from scratch to predict whether a college is private or public (College_Data.csv).
Advanced Programming, Project 3. Students: <NAME_A> and <NAME_B>.

## Structure

```
college-knn-project/
├── Dataset/College_Data.csv     <- put the dataset here
├── src/
│   ├── data_preprocessing.py    Loading, encoding, splitting, scaling   (Partner A)
│   ├── knn.py                   Manual k-NN functions                   (Partner B)
│   ├── evaluation.py            Accuracy, confusion matrix, validation  (Partner A)
│   └── main.py                  Runs the complete workflow
├── tests/test_knn.py            Small examples to check each function
├── results/                     accuracy_vs_k.png, confusion_matrix.png, report.pdf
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
