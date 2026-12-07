import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# run_baselines() takes any (X_train, y_train, X_test, y_test), so the same
# function works on MNIST now and on our classmates' data later.
# X must be shape (N, 784), values 0-1.  y must be a 1-D array of labels.


# how many MNIST images to use: train / test
TRAIN_SIZE = 10000        # SVM is slow on all 60,000 images, 10,000 is enough for a comparison
TEST_SIZE = 2000
SEED = 42   # random choices the same every run
outDir = Path(__file__).resolve().parent.parent / "report"


def get_models():
    return {
        "kNN (k=3)": KNeighborsClassifier(n_neighbors=3),
        "SVM (RBF)": SVC(kernel="rbf", C=5, gamma="scale"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    }

# kNN measures how close the new image is to every training image  --> dist formula
# takes the 3 closest images --> (k) --> lets them vote

# SVM finds the boundary between classes with the widest margin --> biggest empty gap between the closest points of two classes
# pixels cant be sep by straight line so kernel lets the boundary b curve
# C is strictness: high C punishes wrong training points more
# gama: how far each training point's influence reaches

# RF builds 100 decision trees
# n_jobs=-1 uses all CPU cores to be faster
# v know what random_state does here :)


def run_baselines(X_train, y_train, X_test, y_test):
    rows = []
    for name, model in get_models().items():
        t0 = time.time()
        model.fit(X_train, y_train)   # learn from the training images
        trainTime = time.time() - t0    # before and after measures the training time in seconds -> comparison table

        pred = model.predict(X_test)   # guess the test images -> never seen these images or their real labels, which keeps the test honest
        acc = accuracy_score(y_test, pred)   # correct / total  --> how correct it is
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)

        # precision: TP / (TP + FP)
        # recall score: TP / (TP + FN)
        # f1 score: 2 * P * R / (P + R)

        rows.append({"model": name, "accuracy": round(acc, 4), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "train_time_s": round(trainTime, 1)})
        print(f"{name}: accuracy {acc:.4f}  (trained in {trainTime:.1f}s)")
    return pd.DataFrame(rows)

# each model adds one dictionary (one row), at the end pd turns the list of rows into a table

# train times are only comparable on the same computer. The baselines run
# compiled C code inside sklearn, while our engine is plain NumPy

def load_mnist():
    from sklearn.datasets import fetch_openml
    
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X = X.astype(np.float32) / 255.0     # 0-255 -> 0-1, same as our own images
    y = y.astype(int)
    
    # first 60,000 = train, last 10,000 = test (the standard MNIST split)
    Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
    rng = np.random.default_rng(SEED)
    i = rng.choice(len(Xtr), TRAIN_SIZE, replace=False)
    j = rng.choice(len(Xte), TEST_SIZE, replace=False)

    return Xtr[i], ytr[i], Xte[j], yte[j]

# load_mnist() is the ONE shared MNIST split. pytorch_mlp.py already imports it,
# and our engine's training script must import it too, so every model in the results table
# is trained and tested on exactly the same images


# everything below only runs when this file is run directly (python baselines.py).
# Without this guard, `from baselines import load_mnist` in pytorch_mlp.py (or in train.py) would
# retrain kNN, SVM and Random Forest every single time just because of the import.
if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_mnist()
    print("train:", Xtr.shape, "test:", Xte.shape)

    results = run_baselines(Xtr, ytr, Xte, yte)
    print("\n", results.to_string(index=False))

    outDir.mkdir(parents=True, exist_ok=True)   # parents=True so it also works if report/ is missing
    results.to_csv(outDir / "baselines_mnist.csv", index=False)