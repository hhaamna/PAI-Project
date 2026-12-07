"""
training/train.py
=================
JOB OF THIS FILE: train OUR from-scratch MLP (the engine) and measure it.

The loop is always the same 4 steps (this is the heart of the whole project):

    1. forward pass   : push a batch of images through the network -> scores
    2. loss           : cross-entropy says how wrong the scores are
    3. backward pass  : loss.backward() fills .grad of every weight (chain rule)
    4. optimizer step : SGD / Adam nudges each weight against its gradient
    (+ zero the old gradients first, otherwise they pile up)

Run examples (from inside the training/ folder):
    python train.py --task mnist                  # both SGD and Adam on MNIST
    python train.py --task chars --optimizer adam
    python train.py --task writers

Output: report/our_mlp_<task>.csv   <- results_table.py already reads this file
        report/our_loss_<task>.png, report/our_confusion_<task>.png
"""

import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                    # so "import engine..." works from anywhere
from load_data import get_task_data, SEED        # same folder

# ============================================================================
# ENGINE ADAPTER  (the ONLY place that touches the engine's names)
# ----------------------------------------------------------------------------
# The engine is being written by your friend. I don't know her exact names yet,
# so I assumed the most natural ones from the roadmap. If anything differs,
# fix it HERE and nothing else in this file or in generalization needs to change.
#
#   engine/tensor.py : Tensor(data)  with .data (numpy), .grad, .backward()
#   engine/layers.py : MLP(n_in, n_hidden, n_out)
#                        model(Tensor) -> Tensor of scores (logits)
#                        model.parameters() -> list of Tensors (weights/biases)
#   engine/loss.py   : cross_entropy(logits_tensor, labels_numpy_int_array) -> scalar Tensor
#   engine/optim.py  : SGD(params, lr) , Adam(params, lr)
#                        both have .zero_grad() and .step()
# ============================================================================
from engine.tensor import Tensor
from engine.layers import MLP
from engine.loss import cross_entropy
from engine.optim import SGD, Adam

# same hyper-parameters as pytorch_mlp.py, so the comparison is fair
EPOCHS = 20
BATCH_SIZE = 64
HIDDEN = 128
LEARNING_RATES = {"SGD": 0.1, "Adam": 0.001}

REPORT_DIR = ROOT / "report"


# ============================================================================
# TRAINING
# ============================================================================
def train_model(X_train, y_train, num_classes, optimizer_name="Adam",
                epochs=EPOCHS, batch_size=BATCH_SIZE, hidden=HIDDEN, verbose=True):
    """
    Trains a fresh MLP (784 -> hidden -> num_classes) and returns
    (model, per_epoch_losses, training_time_in_seconds).

    num_classes is the ONLY thing that changes between tasks:
        MNIST 10 | characters 36 | writers = number of writers
    """
    np.random.seed(SEED)                       # same start weights every run (if engine uses np.random)
    rng = np.random.default_rng(SEED)          # controls batch shuffling

    model = MLP(784, hidden, num_classes)
    params = model.parameters()
    optimizer = SGD(params, lr=LEARNING_RATES["SGD"]) if optimizer_name == "SGD" \
        else Adam(params, lr=LEARNING_RATES["Adam"])

    losses = []
    t0 = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(X_train))   # shuffle every epoch so batches differ
        epoch_loss = 0.0

        for start in range(0, len(X_train), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = X_train[idx], y_train[idx]

            optimizer.zero_grad()               # clear gradients from the previous batch
            scores = model(Tensor(xb))          # 1. forward pass
            loss = cross_entropy(scores, yb)    # 2. how wrong are we?
            loss.backward()                     # 3. backward pass (chain rule through the whole graph)
            optimizer.step()                    # 4. nudge every weight

            epoch_loss += float(loss.data) * len(idx)   # weighted, because the last batch is smaller

        losses.append(epoch_loss / len(X_train))
        if verbose:
            print(f"{optimizer_name} epoch {epoch + 1}/{epochs}  loss {losses[-1]:.4f}")

    return model, losses, time.time() - t0


# ============================================================================
# PREDICTING + METRICS
# ============================================================================
def predict(model, X, batch_size=1000):
    """Class with the biggest score wins. Done in chunks so memory stays small."""
    preds = []
    for start in range(0, len(X), batch_size):
        scores = model(Tensor(X[start:start + batch_size]))
        preds.append(scores.data.argmax(axis=1))
    return np.concatenate(preds)


def evaluate(y_true, y_pred, name, train_time):
    """One row in EXACTLY the format results_table.py expects (same columns as the other models)."""
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"model": name, "accuracy": round(acc, 4), "precision": round(p, 4),
            "recall": round(r, 4), "f1": round(f1, 4), "train_time_s": round(train_time, 1)}


def page_level_accuracy(meta_test, y_pred, y_true):
    """
    Writer identification at PAGE level (proposal, section 6):
    every character on a page votes for a writer, the most-voted writer
    becomes the prediction for the whole page. Voting cancels out single
    wrong characters, so this is usually much higher than character accuracy.
    """
    df = meta_test.copy()
    df["pred"], df["true"] = y_pred, y_true
    correct = 0
    pages = df.groupby("page")
    for _, g in pages:
        voted = np.bincount(g["pred"]).argmax()      # most common prediction on this page
        correct += int(voted == g["true"].iloc[0])   # all chars on a page have the same true writer
    return correct / pages.ngroups


# ============================================================================
# PLOTS (they go into the final report)
# ============================================================================
def plot_losses(all_losses, task):
    plt.figure()
    for name, losses in all_losses.items():
        plt.plot(range(1, len(losses) + 1), losses, label=name)
    plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend()
    plt.title(f"Our MLP on {task}")
    plt.savefig(REPORT_DIR / f"our_loss_{task}.png", dpi=120)
    plt.close()


def plot_confusion(y_true, y_pred, class_names, task, title):
    """Rows = true class, columns = predicted. Bright off-diagonal cells = mix-ups (0 vs O, 1 vs I ...)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(class_names)), class_names, rotation=90, fontsize=7)
    plt.yticks(range(len(class_names)), class_names, fontsize=7)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"our_confusion_{task}.png", dpi=120)
    plt.close()


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="mnist", choices=["mnist", "chars", "writers"])
    parser.add_argument("--optimizer", default="both", choices=["sgd", "adam", "both"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    REPORT_DIR.mkdir(exist_ok=True)
    Xtr, ytr, Xte, yte, info = get_task_data(args.task)
    print(f"task={args.task}  train {Xtr.shape}  test {Xte.shape}  classes {info['num_classes']}")

    optimizers = ["SGD", "Adam"] if args.optimizer == "both" else [args.optimizer.upper() if args.optimizer == "sgd" else "Adam"]

    rows, all_losses, best = [], {}, None
    for opt in optimizers:
        model, losses, t = train_model(Xtr, ytr, info["num_classes"], opt, epochs=args.epochs)
        pred = predict(model, Xte)
        row = evaluate(yte, pred, f"Our MLP ({opt})", t)
        rows.append(row)
        all_losses[opt] = losses
        print(row)

        # writer task: also report the page-voting accuracy
        if args.task == "writers" and info["meta_test"] is not None:
            print(f"{opt} page-level writer accuracy: {page_level_accuracy(info['meta_test'], pred, yte):.4f}")

        if best is None or row["accuracy"] > best[0]:
            best = (row["accuracy"], pred, opt)

    results = pd.DataFrame(rows)
    print("\n", results.to_string(index=False))
    results.to_csv(REPORT_DIR / f"our_mlp_{args.task}.csv", index=False)   # results_table.py picks this up
    plot_losses(all_losses, args.task)
    plot_confusion(yte, best[1], info["class_names"], args.task, f"Our MLP ({best[2]}) - {args.task}")
