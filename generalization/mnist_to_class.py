"""
generalization/mnist_to_class.py
================================
THE QUESTION: a model that scores ~97% on MNIST - does it still work on
digits written by our classmates with ordinary pens and phone cameras?

This is the "real weakness of machine learning" part of the proposal (Stage 5).

Steps:
    1. Train our MLP on MNIST only.
    2. Test it on (a) the MNIST test set  and  (b) classmates' digits (0-9 only).
    3. generalization drop = accuracy(a) - accuracy(b)
    4. EXPLORE WHY: compare the pictures themselves (ink amount, centring), per-digit errors.
    5. DOES BETTER PREPROCESSING HELP?  re-centre classmates' digits MNIST-style, test again.
    6. DOES TRAINING ON OUR OWN DATA HELP?  train on classmates' digits (some writers held out),
       and on MNIST + classmates mixed; test on the held-out writers.

Run (from anywhere):   python mnist_to_class.py
Output: report/generalization_results.csv + 3 pictures in report/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))        # so we can reuse the training code, not copy it

from load_data import load_mnist, load_own_data, split_by_writer  # ignore
from train import train_model, predict, EPOCHS    # SAME training loop as everywhere else

REPORT_DIR = ROOT / "report"
OPTIMIZER = "Adam"        # change to "SGD" if you want; just keep it the same in all steps


def accuracy(model, X, y):
    return float((predict(model, X) == y).mean())

# helpers to understand WHY the drop happens
def recentre_by_mass(X):
    """
    MNIST digits are centred by their CENTRE OF MASS (the 'average ink position')
    at the middle of the 28x28 grid. process.py centres by the BOUNDING BOX instead.
    For a '7' or '4' these two centres differ, so the network sees the digit shifted.
    Here we shift every image so its centre of mass sits at the middle, like MNIST.
    """
    out = np.zeros_like(X)
    rows, cols = np.mgrid[0:28, 0:28]
    for k, flat in enumerate(X):
        img = flat.reshape(28, 28)
        total = img.sum()
        if total == 0:                                    # blank image, nothing to move
            out[k] = flat
            continue
        cy = (img * rows).sum() / total                   # ink-weighted average row
        cx = (img * cols).sum() / total                   # ink-weighted average column
        dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
        out[k] = np.roll(np.roll(img, dy, axis=0), dx, axis=1).reshape(-1)   # 4px black border so roll is safe
    return out


def describe(X, name):
    """Simple numbers that show how the two datasets 'look' different to the network."""
    imgs = X.reshape(-1, 28, 28)
    ink = (imgs > 0.1).mean(axis=(1, 2))                  # fraction of pixels that are ink
    rows, cols = np.mgrid[0:28, 0:28]
    mass = imgs.sum(axis=(1, 2)) + 1e-9
    cy = (imgs * rows).sum(axis=(1, 2)) / mass
    cx = (imgs * cols).sum(axis=(1, 2)) / mass
    print(f"{name:12s} ink coverage {ink.mean():.3f} | mean pixel {X.mean():.3f} | "
          f"centre of mass (row {cy.mean():.1f}, col {cx.mean():.1f})")


def show_samples(X_mnist, X_class, path):
    """Side-by-side pictures: what the network trained on vs what we ask it to read."""
    fig, axes = plt.subplots(2, 10, figsize=(14, 3.2))
    for i in range(10):
        axes[0, i].imshow(X_mnist[i].reshape(28, 28), cmap="gray"); axes[0, i].axis("off")
        axes[1, i].imshow(X_class[i * max(1, len(X_class) // 10)].reshape(28, 28), cmap="gray"); axes[1, i].axis("off")
    axes[0, 0].set_title("MNIST", loc="left"); axes[1, 0].set_title("classmates", loc="left")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_confusion(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(10))
    plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="Blues")
    plt.xticks(range(10)); plt.yticks(range(10))
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title("MNIST-trained model on classmates' digits")
    plt.colorbar(); plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()

# main experiment
def main():
    REPORT_DIR.mkdir(exist_ok=True)

    # ---- data -----------------------------------------------------------------
    Xtr, ytr, Xte, yte = load_mnist()
    Xall, meta = load_own_data()
    is_digit = meta["label"].str.isdigit().to_numpy()      # keep only 0-9, the model has 10 outputs
    Xc, yc = Xall[is_digit], meta.loc[is_digit, "y_char"].to_numpy()   # for digits, class index == the digit
    meta_c = meta[is_digit].reset_index(drop=True)
    print(f"classmates' digit images: {len(Xc)} from writers {sorted(meta_c['writer'].unique())}")

    # ---- 1-3. train on MNIST only, test on both -------------------------------
    print("\n=== Step 1: train on MNIST only ===")
    model, _, _ = train_model(Xtr, ytr, 10, OPTIMIZER)
    acc_mnist = accuracy(model, Xte, yte)
    acc_class = accuracy(model, Xc, yc)
    drop = acc_mnist - acc_class
    print(f"\nMNIST test accuracy      : {acc_mnist:.4f}")
    print(f"classmates' digits       : {acc_class:.4f}")
    print(f"GENERALIZATION DROP      : {drop:.4f}  ({drop * 100:.1f} percentage points)")

    results = [
        {"experiment": "MNIST -> MNIST test", "accuracy": acc_mnist},
        {"experiment": "MNIST -> classmates' digits", "accuracy": acc_class},
        {"experiment": "generalization drop", "accuracy": drop},
    ]

    # ---- 4. why? ---------------------------------------------------------------
    print("\n=== Step 2: how do the images differ? ===")
    describe(Xtr, "MNIST")
    describe(Xc, "classmates")
    show_samples(Xtr, Xc, REPORT_DIR / "generalization_samples.png")

    pred_c = predict(model, Xc)
    plot_confusion(yc, pred_c, REPORT_DIR / "generalization_confusion.png")
    per_digit = pd.Series({d: float((pred_c[yc == d] == d).mean()) for d in range(10) if (yc == d).any()})
    print("\naccuracy per digit on classmates' data:\n", per_digit.round(3).to_string())

    # ---- 5. better preprocessing? ---------------------------------------------
    print("\n=== Step 3: re-centre classmates' digits MNIST-style ===")
    Xc_centred = recentre_by_mass(Xc)
    acc_centred = accuracy(model, Xc_centred, yc)
    print(f"classmates' digits, centre-of-mass fixed: {acc_centred:.4f} (before: {acc_class:.4f})")
    results.append({"experiment": "MNIST -> classmates (re-centred)", "accuracy": acc_centred})

    # ---- 6. training on our own data? -----------------------------------------
    print("\n=== Step 4: does training on classmates' digits close the gap? ===")
    # hold out whole writers so the test is honest (same rule as the chars task)
    Xc_tr, yc_tr, Xc_te, yc_te, _ = split_by_writer(Xc, yc, meta_c)
    print(f"own-data train {Xc_tr.shape}, held-out writers test {Xc_te.shape}")

    # baseline for a fair comparison: MNIST-only model on the SAME held-out writers
    acc_base = accuracy(model, Xc_te, yc_te)
    results.append({"experiment": "MNIST-only model on held-out writers", "accuracy": acc_base})

    own_model, _, _ = train_model(Xc_tr, yc_tr, 10, OPTIMIZER, verbose=False)
    acc_own = accuracy(own_model, Xc_te, yc_te)
    results.append({"experiment": "trained on classmates only -> held-out writers", "accuracy": acc_own})

    mix_X = np.concatenate([Xtr, Xc_tr])                  # MNIST + our digits together
    mix_y = np.concatenate([ytr, yc_tr])
    mix_model, _, _ = train_model(mix_X, mix_y, 10, OPTIMIZER, verbose=False)
    acc_mix = accuracy(mix_model, Xc_te, yc_te)
    results.append({"experiment": "MNIST + classmates mix -> held-out writers", "accuracy": acc_mix})

    print(f"MNIST only            : {acc_base:.4f}")
    print(f"classmates only       : {acc_own:.4f}")
    print(f"MNIST + classmates mix: {acc_mix:.4f}")

    # ---- save for the report ----------------------------------------------------
    out = pd.DataFrame(results)
    out["accuracy"] = out["accuracy"].round(4)
    out.to_csv(REPORT_DIR / "generalization_results.csv", index=False)
    print("\n", out.to_string(index=False))


if __name__ == "__main__":
    main()
