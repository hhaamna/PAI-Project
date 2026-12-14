import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from load_data import ROOT, load_mnist, load_own_data, deskew
from train import train_model, predict    # SAME training loop as everywhere else

REPORT_DIR = ROOT / "report"
OPTIMIZER = "Adam"        # change to "SGD" if you want just keep it the same in all steps


def accuracy(model, X, y):
    return float((predict(model, X) == y).mean())

# helpers to understand WHY the drop happens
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
        axes[1, i].imshow(X_class[i * len(X_class) // 10].reshape(28, 28), cmap="gray"); axes[1, i].axis("off")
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

    Xtr, ytr, Xte, yte = load_mnist()
    Xall, meta = load_own_data()
    is_digit = meta["label"].str.isdigit().to_numpy()      # keep only 0-9, the model has 10 outputs
    if not is_digit.any():
        raise ValueError("no digit images in data/processed, add pages that contain 0-9")
    Xc, yc = Xall[is_digit], meta.loc[is_digit, "y_char"].to_numpy()
    writers = meta.loc[is_digit, "writer"].to_numpy()
    names = sorted(set(writers))
    print(f"classmates' digit images: {len(Xc)} from writers {names}")

    print("\nHow do the images differ?")
    describe(Xtr, "MNIST")
    describe(Xc, "classmates")
    show_samples(Xtr, Xc, REPORT_DIR / "generalization_samples.png")

    results = []
    def record(name, acc):
        results.append({"experiment": name, "accuracy": round(acc, 4)})
        print(f"{name}: {acc:.4f}")

    print("\nTrain on MNIST only")
    plain, _, _ = train_model(Xtr, ytr, 10, OPTIMIZER, verbose=False)
    acc_mnist, acc_class = accuracy(plain, Xte, yte), accuracy(plain, Xc, yc)
    record("MNIST -> MNIST test", acc_mnist)
    record("MNIST -> classmates", acc_class)
    record("generalization drop", acc_mnist - acc_class)

    # same slant removal on BOTH sides, plus random styles while training
    Xtr_d, Xc_d = deskew(Xtr), deskew(Xc)
    robust, _, _ = train_model(Xtr_d, ytr, 10, OPTIMIZER, verbose=False, augment=True)
    record("MNIST (deskew + augment) -> MNIST test", accuracy(robust, deskew(Xte), yte))
    record("MNIST (deskew + augment) -> classmates", accuracy(robust, Xc_d, yc))

    pred_c = predict(robust, Xc_d)
    plot_confusion(yc, pred_c, REPORT_DIR / "generalization_confusion.png")
    print("\naccuracy per digit (deskew + augment model):")
    for d in range(10):
        if (yc == d).any():
            print(f"  {d}: {(pred_c[yc == d] == d).mean():.3f}  ({(yc == d).sum()} images)")

    # leave one writer out: every writer is tested once by a model that never saw them
    if len(names) < 2:
        print("\nneed at least 2 writers to test training on classmates' digits, skipped")
    else:
        print("\nLeave-one-writer-out")
        correct = 0
        for w in names:
            test = writers == w
            repeat = max(1, len(Xtr_d) // (5 * int((~test).sum())))    # so our few images are not drowned by MNIST
            mix_X = np.concatenate([Xtr_d] + [Xc_d[~test]] * repeat)
            mix_y = np.concatenate([ytr] + [yc[~test]] * repeat)
            mixed, _, _ = train_model(mix_X, mix_y, 10, OPTIMIZER, verbose=False, augment=True)
            hits = int((predict(mixed, Xc_d[test]) == yc[test]).sum())
            print(f"  held out {w}: {hits / test.sum():.4f}")
            correct += hits
        record("MNIST + classmates mix -> unseen writers", correct / len(yc))

    out = pd.DataFrame(results)
    out.to_csv(REPORT_DIR / "generalization_results.csv", index=False)
    print("\n", out.to_string(index=False))


if __name__ == "__main__":
    main()
