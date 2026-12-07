import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from load_data import load_mnist, load_own_data, split_by_writer  # ignore
from train import train_model, predict, EPOCHS    # SAME training loop as everywhere else

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))        # so we can reuse the training code, not copy it

REPORT_DIR = ROOT / "report"
OPTIMIZER = "Adam"        # change to "SGD" if you want; just keep it the same in all steps


def accuracy(model, X, y):
    return float((predict(model, X) == y).mean())

# helpers to understand WHY the drop happens
def recentre_by_mass(X):

    out = np.zeros_like(X)
    rows, cols = np.mgrid[0:28, 0:28]
    for k, flat in enumerate(X):
        img = flat.reshape(28, 28)
        total = img.sum()
        if total == 0:     # blank image, nothing to move
            out[k] = flat
            continue
        cy = (img * rows).sum() / total     # ink-weighted average row
        cx = (img * cols).sum() / total    # ink-weighted average column
        dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
        out[k] = np.roll(np.roll(img, dy, axis=0), dx, axis=1).reshape(-1)   # 4px black border so roll is safe
    return out


def describe(X, name):
    imgs = X.reshape(-1, 28, 28)
    ink = (imgs > 0.1).mean(axis=(1, 2))    # fraction of pixels that are ink
    rows, cols = np.mgrid[0:28, 0:28]
    mass = imgs.sum(axis=(1, 2)) + 1e-9
    cy = (imgs * rows).sum(axis=(1, 2)) / mass
    cx = (imgs * cols).sum(axis=(1, 2)) / mass
    print(f"{name:12s} ink coverage {ink.mean():.3f} | mean pixel {X.mean():.3f} | "
          f"centre of mass (row {cy.mean():.1f}, col {cx.mean():.1f})")


def show_samples(X_mnist, X_class, path):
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

# our main exp.
def main():
    REPORT_DIR.mkdir(exist_ok=True)

    # data
    Xtr, ytr, Xte, yte = load_mnist()
    Xall, meta = load_own_data()
    is_digit = meta["label"].str.isdigit().to_numpy()      # keep only 0-9, the model has 10 outputs
    Xc, yc = Xall[is_digit], meta.loc[is_digit, "y_char"].to_numpy()   # for digits, class index == the digit
    meta_c = meta[is_digit].reset_index(drop=True)
    print(f"classmates' digit images: {len(Xc)} from writers {sorted(meta_c['writer'].unique())}")

    # train on MNIST only test on both
    print("\nTrain on MNIST only")
    model, _, _ = train_model(Xtr, ytr, 10, OPTIMIZER)
    acc_mnist = accuracy(model, Xte, yte)
    acc_class = accuracy(model, Xc, yc)
    drop = acc_mnist - acc_class
    print(f"\nMNIST test accuracy: {acc_mnist:.4f}")
    print(f"classmates' digits: {acc_class:.4f}")
    print(f"GENERALIZATION DROP: {drop:.4f}  ({drop * 100:.1f} percentage points)")

    results = [
        {"experiment": "MNIST -> MNIST test", "accuracy": acc_mnist},
        {"experiment": "MNIST -> classmates' digits", "accuracy": acc_class},
        {"experiment": "generalization drop", "accuracy": drop},
    ]

    # why
    print("\nHow do the images differ?")
    describe(Xtr, "MNIST")
    describe(Xc, "classmates")
    show_samples(Xtr, Xc, REPORT_DIR / "generalization_samples.png")

    pred_c = predict(model, Xc)
    plot_confusion(yc, pred_c, REPORT_DIR / "generalization_confusion.png")
    per_digit = pd.Series({d: float((pred_c[yc == d] == d).mean()) for d in range(10) if (yc == d).any()})
    print("\naccuracy per digit on classmates' data:\n", per_digit.round(3).to_string())

    # better preprocessing
    print("\nRe-centre classmates' digits MNIST-style")
    Xc_centred = recentre_by_mass(Xc)
    acc_centred = accuracy(model, Xc_centred, yc)
    print(f"classmates' digits, centre-of-mass fixed: {acc_centred:.4f} (before: {acc_class:.4f})")
    results.append({"experiment": "MNIST -> classmates (re-centred)", "accuracy": acc_centred})

    # training on our own data
    print("\nDoes training on classmates' digits close the gap?")
    # hold out whole writers so the test is honest (same rule as the chars task)
    Xc_tr, yc_tr, Xc_te, yc_te, _ = split_by_writer(Xc, yc, meta_c)
    print(f"own-data train {Xc_tr.shape}, held-out writers test {Xc_te.shape}")

    # baseline for a fair comparison: MNIST-only model on the SAME held-out writers
    acc_base = accuracy(model, Xc_te, yc_te)
    results.append({"experiment": "MNIST-only model on held-out writers", "accuracy": acc_base})

    own_model, _, _ = train_model(Xc_tr, yc_tr, 10, OPTIMIZER, verbose=False)
    acc_own = accuracy(own_model, Xc_te, yc_te)
    results.append({"experiment": "trained on classmates only -> held-out writers", "accuracy": acc_own})

    mix_X = np.concatenate([Xtr, Xc_tr])      # MNIST + our digits together
    mix_y = np.concatenate([ytr, yc_tr])
    mix_model, _, _ = train_model(mix_X, mix_y, 10, OPTIMIZER, verbose=False)
    acc_mix = accuracy(mix_model, Xc_te, yc_te)
    results.append({"experiment": "MNIST + classmates mix -> held-out writers", "accuracy": acc_mix})

    print(f"MNIST only            : {acc_base:.4f}")
    print(f"classmates only       : {acc_own:.4f}")
    print(f"MNIST + classmates mix: {acc_mix:.4f}")

    out = pd.DataFrame(results)
    out["accuracy"] = out["accuracy"].round(4)
    out.to_csv(REPORT_DIR / "generalization_results.csv", index=False)
    print("\n", out.to_string(index=False))


if __name__ == "__main__":
    main()
