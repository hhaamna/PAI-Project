import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from train import CLASSES, ROOT, engine, load_own_data, predict, segment_photo, train_model

MODEL_PATH = ROOT / "models" / "char_model.npz"
REPORT_DIR = ROOT / "report"
TRAIN_PER_CLASS, TEST_PER_CLASS, SEED = 1000, 200, 42


def to_our_style(img):
    # make an EMNIST character look like our crops: longest side 20 px, centred by centre of mass
    ys, xs = np.nonzero(img > 30)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    if len(xs) == 0:
        return canvas.astype(np.float32)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = 20.0 / max(crop.shape)
    w, h = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
    top, left = (28 - h) // 2, (28 - w) // 2
    canvas[top:top + h, left:left + w] = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.moments(canvas)
    shift = np.float32([[1, 0, round(14 - m["m10"] / m["m00"])], [0, 1, round(14 - m["m01"] / m["m00"])]])
    canvas = cv2.warpAffine(canvas, shift, (28, 28)).astype(np.float32)
    return canvas / max(canvas.max(), 1.0)


def load_emnist(train, per_class):
    from torchvision.datasets import EMNIST     # only used to download and read the data

    ds = EMNIST(root=str(ROOT / "data" / "emnist"), split="byclass", train=train, download=True)
    images = ds.data.numpy().transpose(0, 2, 1)     # EMNIST is stored sideways, this turns it upright
    labels = ds.targets.numpy().copy()
    labels[labels >= 36] -= 26                      # a-z -> A-Z, so 62 classes become our 36
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), min(per_class, int((labels == c).sum())), replace=False)
                          for c in range(36)])      # same number per class, digits do not dominate
    X = np.array([to_our_style(images[i]).reshape(-1) for i in idx], dtype=np.float32)
    return X, labels[idx]


def train():
    Xtr, ytr = load_emnist(True, TRAIN_PER_CLASS)
    Xte, yte = load_emnist(False, TEST_PER_CLASS)
    print("EMNIST train:", Xtr.shape, "test:", Xte.shape)
    model, _, seconds = train_model(Xtr, ytr, len(CLASSES), "Adam")

    results = [{"test_data": "EMNIST test", "accuracy": round(float((predict(model, Xte) == yte).mean()), 4),
                "images": len(yte)}]
    try:
        X, meta = load_own_data()
        y = meta["y_char"].to_numpy()
        results.append({"test_data": "our handwriting", "accuracy": round(float((predict(model, X) == y).mean()), 4),
                        "images": len(y)})
    except FileNotFoundError as e:
        print("our handwriting skipped:", e)

    table = pd.DataFrame(results)
    print(f"\ntrained in {seconds:.1f}s\n{table.to_string(index=False)}")
    REPORT_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORT_DIR / "emnist_results.csv", index=False)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    np.savez(MODEL_PATH, W1=model.layers[0].W.data, b1=model.layers[0].b.data,
             W2=model.layers[2].W.data, b2=model.layers[2].b.data)
    print("saved ->", MODEL_PATH)


def read_photo(path, ink="auto", truth=None):
    if not MODEL_PATH.exists():
        raise FileNotFoundError("run first:  python training/emnist_chars.py --train")
    w = np.load(MODEL_PATH)
    model = engine.MLP(784, w["W1"].shape[1], w["W2"].shape[1])
    model.layers[0].W.data[...], model.layers[0].b.data[...] = w["W1"], w["b1"]
    model.layers[2].W.data[...], model.layers[2].b.data[...] = w["W2"], w["b2"]

    photo = cv2.imread(str(path))
    if photo is None:
        raise FileNotFoundError(f"could not read {path}")
    photo, items, lines = segment_photo(photo, ink)
    pred = [CLASSES[i] for i in predict(model, np.array([img.reshape(-1) for _, img in items]))]

    k = 0
    for n, line in enumerate(lines, 1):
        print(f"line {n}: {' '.join(pred[k:k + len(line)])}")
        k += len(line)

    if truth:
        real = "".join(c for c in truth.upper() if c.isalnum())
        if len(real) == len(pred):
            hits = sum(p == t for p, t in zip(pred, real))
            print(f"{hits}/{len(real)} correct ({hits / len(real):.0%})")
        else:
            print(f"cannot compare: found {len(pred)} characters but you typed {len(real)}")

    for ((x, y, bw, bh), _), p in zip(items, pred):
        cv2.rectangle(photo, (x, y), (x + bw, y + bh), (0, 160, 0), 2)
        cv2.putText(photo, p, (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"emnist_prediction_{Path(path).stem}.png"
    cv2.imwrite(str(out), photo)
    print("picture saved ->", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="download EMNIST, train and save the model")
    parser.add_argument("--predict", metavar="PHOTO", help="read letters and digits in a photo")
    parser.add_argument("--truth", help="what is really written in the photo")
    parser.add_argument("--ink", default="auto", choices=["auto", "dark", "colour"])
    args = parser.parse_args()
    if args.train:
        train()
    elif args.predict:
        read_photo(args.predict, args.ink, args.truth)
    else:
        parser.print_help()