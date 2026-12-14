import time
from pathlib import Path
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
    # new random writing style every time: tilt, size, slant, position, pen thickness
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


#   python training/train.py --save                       train on MNIST once and save the weights
#   python training/train.py --predict photo.png          read the digits in a new photo (no training)

MODEL_PATH = ROOT / "models" / "digit_model.npz"
MIN_AREA = 40     


def save_digit_model(with_own=False, augment=False):
    # trains ONE digit model (Adam) and saves its 4 weight arrays, so it never has to be trained again
    Xtr, ytr, Xte, yte = load_mnist()
    print("MNIST train:", Xtr.shape, "test:", Xte.shape)
    if with_own:
        Xall, meta = load_own_data()
        digits = meta["label"].str.isdigit().to_numpy()   # keep 0-9 only, the model has 10 outputs
        Xc, yc = Xall[digits], meta.loc[digits, "y_char"].to_numpy()
        repeat = max(1, len(Xtr) // (5 * len(Xc)))               
        Xtr, ytr = np.concatenate([Xtr] + [Xc] * repeat), np.concatenate([ytr] + [yc] * repeat)
        print(f"added {len(Xc)} classmate digits (x{repeat}) -> training on {len(Xtr)} images")
    model, _, seconds = train_model(Xtr, ytr, 10, "Adam", augment=augment)
    print(f"\ntrained in {seconds:.1f}s | accuracy on the MNIST test set: {(predict(model, Xte) == yte).mean():.4f}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    np.savez(MODEL_PATH, W1=model.layers[0].W.data, b1=model.layers[0].b.data,
             W2=model.layers[2].W.data, b2=model.layers[2].b.data)
    print("saved ->", MODEL_PATH)


def load_digit_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run:  python training/train.py --save")
    w = np.load(MODEL_PATH)
    model = engine.MLP(784, w["W1"].shape[1], w["W2"].shape[1])
    model.layers[0].W.data[...], model.layers[0].b.data[...] = w["W1"], w["b1"]
    model.layers[2].W.data[...], model.layers[2].b.data[...] = w["W2"], w["b2"]
    return model


def segment_photo(colour, ink="auto"):
    try:
        add_to_path("process.py")
        from process import merge_parts # type: ignore
    except FileNotFoundError:
        add_to_path("preprocess.py")
        from preprocess import merge_parts # type: ignore

    if colour.shape[1] > 1600:
        colour = cv2.resize(colour, None, fx=1600 / colour.shape[1], fy=1600 / colour.shape[1], interpolation=cv2.INTER_AREA)
    chroma = (colour.max(axis=2).astype(np.int16) - colour.min(axis=2)).astype(np.uint8)
    chroma = cv2.GaussianBlur(chroma, (3, 3), 0)
    chroma = np.clip(chroma - float(np.median(chroma)), 0, 255).astype(np.uint8)
    if ink == "auto":
        ink = "colour" if np.percentile(chroma, 99) > 40 else "dark"
    if ink == "colour":
        _, binary = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        grey = cv2.GaussianBlur(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        binary = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, binary.shape[1] // 10), 1))
        binary = cv2.subtract(binary, cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel))     # remove ruled lines
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    print("ink mode:", ink)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if MIN_AREA <= b[2] * b[3] <= 0.10 * binary.size]
    if not boxes:
        raise ValueError("no characters found in the photo")
    boxes = merge_parts(boxes)
    medianH = np.median([h for (x, y, w, h) in boxes])
    boxes = [b for b in boxes if b[3] >= 0.4 * medianH]

    # group into lines, then left to right. same rule as process.py
    typical = np.median([h for (x, y, w, h) in boxes])
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    lines, current = [], [boxes[0]]
    for b in boxes[1:]:
        if abs((b[1] + b[3] / 2) - np.mean([k[1] + k[3] / 2 for k in current])) > typical:
            lines.append(current)
            current = [b]
        else:
            current.append(b)
    lines.append(current)
    boxes = [b for line in lines for b in sorted(line, key=lambda b: b[0])]

    items = []
    for (x, y, w, h) in boxes:
        crop = binary[y:y + h, x:x + w]
        stroke = 4 * float(cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, 3)[1:-1, 1:-1][crop > 0].mean()) if crop.any() else 0
        grow = int(round(2.5 * max(w, h) / 20.0 - stroke))      # thicken thin pens to about MNIST stroke width
        if grow > 0:
            crop = cv2.dilate(np.pad(crop, grow), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow + 1, grow + 1)))
            ys, xs = np.nonzero(crop)
            crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h2, w2 = crop.shape
        s = 20.0 / max(w2, h2)
        crop = cv2.resize(crop, (max(1, round(w2 * s)), max(1, round(h2 * s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        top, left = (28 - crop.shape[0]) // 2, (28 - crop.shape[1]) // 2
        canvas[top:top + crop.shape[0], left:left + crop.shape[1]] = crop
        m = cv2.moments(canvas)
        if m["m00"] > 0:                                         
            canvas = cv2.warpAffine(canvas, np.float32([[1, 0, round(14 - m["m10"] / m["m00"])],
                                                        [0, 1, round(14 - m["m01"] / m["m00"])]]), (28, 28))
        canvas = canvas.astype(np.float32)
        items.append(((x, y, w, h), canvas / max(canvas.max(), 1.0)))
    return colour, items, lines


def detect_digits(path, ink="auto", truth=None):
    # loads the saved model (no training). reads the digits in a new photo, prints them and saves a picture
    model = load_digit_model()
    photo = cv2.imread(str(path))
    if photo is None:
        raise FileNotFoundError(f"could not read {path}")
    photo, items, lines = segment_photo(photo, ink)

    scores = model(np.array([img.reshape(-1) for _, img in items], dtype=np.float64)).data
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    pred, conf = probs.argmax(axis=1), probs.max(axis=1)

    k = 0
    for n, line in enumerate(lines, 1):
        print(f"line {n}: {' '.join(str(pred[k + i]) for i in range(len(line)))}")
        k += len(line)
    print(f"\nfound {len(pred)} characters, average confidence {conf.mean():.0%}")

    if truth:
        digits = "".join(c for c in truth if c.isdigit())
        if len(digits) == len(pred):
            hits = sum(str(p) == t for p, t in zip(pred, digits))
            print(f"checked against '{digits}': {hits}/{len(digits)} correct ({hits / len(digits):.0%})")
        else:
            print(f"cannot compare: found {len(pred)} characters but you gave {len(digits)} digits")

    shown = photo.copy()
    for ((x, y, w, h), _), p in zip(items, pred):
        cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 160, 0), 2)
        cv2.putText(shown, str(p), (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"prediction_{Path(path).stem}.png"
    cv2.imwrite(str(out), shown)
    print("picture saved ->", out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="train a digit model once and save its weights")
    parser.add_argument("--with-own", action="store_true", help="with --save: also train on classmates' digits")
    parser.add_argument("--augment", action="store_true", help="with --save: random tilt/size/thickness while training")
    parser.add_argument("--predict", metavar="PHOTO", help="read the digits in a new photo using the saved model")
    parser.add_argument("--ink", default="auto", choices=["auto", "dark", "colour"], help="with --predict")
    parser.add_argument("--truth", default=None, help="with --predict: the digits really written, e.g. 2064")
    args = parser.parse_args()

    if args.save:
        save_digit_model(args.with_own, args.augment)
    elif args.predict:
        detect_digits(args.predict, args.ink, args.truth)
    else:
        run_task("mnist", *load_mnist(), 10)      

        # letters + digits from our own pages
        try:
            X, meta = load_own_data()
        except FileNotFoundError as e:
            print("letters skipped:", e)
        else:
            writers = sorted(meta["writer"].unique())
            if (ROOT / "data" / "processed_test" / "images.npy").exists():   # your separate test folder
                Xt, metaT = load_own_data("processed_test")
                print(f"letters: training on data/processed, testing on data/test ({len(Xt)} characters)")
                seen = sorted(set(writers) & set(metaT["writer"]))
                if seen:
                    print("note: these test writers are also in training:", seen)
                run_task("chars", X, meta["y_char"].to_numpy(), Xt, metaT["y_char"].to_numpy(), len(CLASSES), augment=True)
            elif len(writers) < 2:
                print("letters skipped: need good pages from at least 2 writers")
            else:
                test = (meta["writer"] == writers[-1]).to_numpy()   
                y = meta["y_char"].to_numpy()
                print(f"letters: testing on unseen writer {writers[-1]}")
                run_task("chars", X[~test], y[~test], X[test], y[test], len(CLASSES), augment=True)