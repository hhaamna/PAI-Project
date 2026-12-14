import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def add_to_path(filename, package=False):
    # find the folder holding `filename`, whatever you named it, and make it importable
    for p in ROOT.rglob(filename):
        if "site-packages" not in p.parts:
            sys.path.insert(0, str(p.parent.parent if package else p.parent))
            return p.parent
    raise FileNotFoundError(f"{filename} not found anywhere inside {ROOT}")


add_to_path("baselines.py")
from baselines import load_mnist  # type: ignore


def load_own_data(name="processed"):
    folder = ROOT / "data" / name
    if not (folder / "images.npy").exists():
        raise FileNotFoundError("run process.py first: data/processed/images.npy is missing")
    X = np.load(folder / "images.npy").reshape(-1, 784).astype(np.float32)
    meta = pd.read_csv(folder / "metadata.csv", dtype={"label": str, "writer": str, "page": str})
    if len(X) != len(meta):
        raise ValueError("images.npy and metadata.csv do not match, run process.py again")
    classes = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    meta["y_char"] = [classes.index(c) for c in meta["label"]]
    return X, meta


def deskew(X):
    # removes slant, so left-leaning and right-leaning writers look alike
    out = np.empty_like(X)
    for i, flat in enumerate(X):
        img = flat.reshape(28, 28)
        m = cv2.moments(img)
        if abs(m["mu02"]) > 1e-3:
            skew = float(np.clip(m["mu11"] / m["mu02"], -0.7, 0.7))
            M = np.float32([[1, skew, -skew * m["m01"] / m["m00"]], [0, 1, 0]])
            img = cv2.warpAffine(img, M, (28, 28), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        out[i] = img.reshape(-1)
    return out