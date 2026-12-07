import time
import cv2
import matplotlib
matplotlib.use("Agg")    # save charts without popup windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from load_data import ROOT, add_to_path, load_mnist, load_own_data

engineDir = add_to_path("tensor.py", package=True)
engine = __import__(engineDir.name)

EPOCHS, BATCH_SIZE, HIDDEN, SEED = 20, 64, 128, 42
LEARNING_RATES = {"SGD": 0.1, "Adam": 0.001}


def augment_batch(X, rng):
    # a new random "writing style" every time: tilt, size, slant, position, pen thickness
    out = np.empty_like(X)
    for i, flat in enumerate(X):
        M = cv2.getRotationMatrix2D((14, 14), rng.uniform(-12, 12), rng.uniform(0.85, 1.15))
        shear = rng.uniform(-0.2, 0.2)
        M[0] += shear * M[1]
        M[0, 2] += rng.uniform(-2, 2) - shear * 14
        M[1, 2] += rng.uniform(-2, 2)
        img = cv2.warpAffine(flat.reshape(28, 28), M, (28, 28))
        r = rng.random()
        if r < 0.2:
            img = cv2.dilate(img, np.ones((2, 2), np.uint8))       # thicker pen
        elif r < 0.3:
            img = 0.5 * img + 0.5 * cv2.erode(img, np.ones((2, 2), np.uint8))   # thinner pen
        out[i] = img.reshape(-1)
    return out


def train_model(X, y, n_classes, optimizerName="Adam", verbose=True, augment=False):
    rng = np.random.default_rng(SEED)
    model = engine.MLP(784, HIDDEN, n_classes, seed=SEED)
    optimizer = getattr(engine, optimizerName)(model.parameters(), lr=LEARNING_RATES[optimizerName])
    losses, t0 = [], time.time()
    for epoch in range(EPOCHS):
        order, total = rng.permutation(len(X)), 0.0
        for start in range(0, len(X), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            xb = augment_batch(X[idx], rng) if augment else X[idx]
            optimizer.zero_grad()
            loss = engine.cross_entropy(model(xb), y[idx])
            loss.backward()
            optimizer.step()
            total += float(loss.data) * len(idx)
        losses.append(total / len(X))
        if verbose:
            print(f"{optimizerName} epoch {epoch + 1}/{EPOCHS}  loss {losses[-1]:.4f}")
    return model, losses, time.time() - t0


def predict(model, X):
    return model.predict(X)


CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
REPORT_DIR = ROOT / "report"


def run_task(task, Xtr, ytr, Xte, yte, n_classes, augment=False):
    # trains with SGD and Adam, saves our_mlp_<task>.csv, our_loss_<task>.png, our_confusion_<task>.png
    REPORT_DIR.mkdir(exist_ok=True)
    rows, losses, preds = [], {}, {}
    for name in ["SGD", "Adam"]:
        model, losses[name], seconds = train_model(Xtr, ytr, n_classes, name, augment=augment)
        preds[name] = predict(model, Xte)
        p, r, f1, _ = precision_recall_fscore_support(yte, preds[name], average="macro", zero_division=0)
        rows.append({"model": f"Our MLP ({name})", "accuracy": round(accuracy_score(yte, preds[name]), 4),
                     "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                     "train_time_s": round(seconds, 1)})
    table = pd.DataFrame(rows)
    table.to_csv(REPORT_DIR / f"our_mlp_{task}.csv", index=False)
    print(table.to_string(index=False))

    plt.figure()
    for name, values in losses.items():
        plt.plot(range(1, EPOCHS + 1), values, label=name)
    plt.xlabel("epoch"); plt.ylabel("training loss"); plt.title(f"Our MLP ({task})"); plt.legend()
    plt.savefig(REPORT_DIR / f"our_loss_{task}.png", dpi=120); plt.close()

    cm = confusion_matrix(yte, preds["Adam"], labels=range(n_classes))
    plt.figure(figsize=(9, 8)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    plt.xticks(range(n_classes), CLASSES[:n_classes]); plt.yticks(range(n_classes), CLASSES[:n_classes])
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"Our MLP, Adam ({task})")
    plt.tight_layout(); plt.savefig(REPORT_DIR / f"our_confusion_{task}.png", dpi=120); plt.close()


if __name__ == "__main__":
    run_task("mnist", *load_mnist(), 10)       # no augmentation: same data as the other models

    # letters + digits from our own pages
    try:
        X, meta = load_own_data()
    except FileNotFoundError as e:
        print("letters skipped:", e)
    else:
        writers = sorted(meta["writer"].unique())
        if len(writers) < 2:
            print("letters skipped: need good pages from at least 2 writers")
        else:
            test = (meta["writer"] == writers[-1]).to_numpy()    # a writer the model never sees
            y = meta["y_char"].to_numpy()
            print(f"letters: testing on unseen writer {writers[-1]}")
            run_task("chars", X[~test], y[~test], X[test], y[test], len(CLASSES), augment=True)