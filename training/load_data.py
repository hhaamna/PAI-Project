"""
This file is the data loading hub for your handwriting recognition project.
Everything that trains a model asks this file for data, so the loading + splitting logic lives in one place.

What we provide:
    load_mnist()            -> MNIST train/test, flattened to (N, 784)
    load_own_data()         -> every page from data/processed/ merged together
    get_task_data(task)     -> ready (X_train, y_train, X_test, y_test, info)
                               for task = "mnist" | "chars" | "writers"
    split_by_writer()       -> hold out whole writers   (character recognition)
    split_by_page()         -> hold out whole pages     (writer identification)

Shapes used everywhere:
    X : (N, 784) float32, values 0-1      (28x28 image flattened)
    y : (N,)     int, class index 0..num_classes-1
"""

from pathlib import Path
import numpy as np
import pandas as pd

# paths (relative to this file, so it works on any laptop, not only D:/FAST/...)
ROOT = Path(__file__).resolve().parent.parent            # PAI_PROJECT/
PROCESSED_DIR = ROOT / "data" / "processed"              # process.py writes here
MNIST_CACHE = ROOT / "data" / "mnist_cache.npz"          # so we download MNIST only once

SEED = 42   # same seed as baselines.py -> all models see the SAME MNIST subset

# 36 classes: digits first, then letters. Position in this string = class index.
# e.g. "0" -> 0, "9" -> 9, "A" -> 10, "Z" -> 35
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_INDEX = {c: i for i, c in enumerate(CHARS)}

# MNIST
def load_mnist(full=False):
    """
    Returns Xtr, ytr, Xte, yte for MNIST.

    full=False (default): the SAME 10,000 train / 2,000 test subset that
        baselines.py and pytorch_mlp.py use. We do this on purpose: the
        comparison table is only fair if every model sees identical data.
        (We repeat the exact same rng calls in the same order, so the random
        picks come out identical.)
    full=True: all 60,000 train / 10,000 test (slow with a pure-NumPy engine).
    """
    if MNIST_CACHE.exists():
        d = np.load(MNIST_CACHE)
        X, y = d["X"], d["y"]
    else:
        from sklearn.datasets import fetch_openml      # needs internet the first time
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        X = X.astype(np.float32) / 255.0               # 0-255 -> 0-1
        y = y.astype(int)
        np.savez_compressed(MNIST_CACHE, X=X, y=y)     # cache for next time

    # standard MNIST split: first 60,000 = train, last 10,000 = test
    Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]

    if full:
        return Xtr, ytr, Xte, yte

    rng = np.random.default_rng(SEED)
    i = rng.choice(len(Xtr), 10000, replace=False)     # identical to baselines.py
    j = rng.choice(len(Xte), 2000, replace=False)
    return Xtr[i], ytr[i], Xte[j], yte[j]


# OUR OWN DATA (classmates' handwriting)
def load_own_data(processed_dir=PROCESSED_DIR):
    """
    preprocess.py now saves ONE merged pair of files for all the pages:
        images.npy      (n_chars, 28, 28) floats 0-1
        metadata.csv    columns: writer, page, position, label     (row i = image i)
    (The old per-page files <page>_images.npy / <page>_metadata.csv are still understood, as a fallback.)

    Returns:
        X    (N, 784) float32
        meta DataFrame with one row per image (same order as X) and an extra
             column "y_char" = class index 0..35 of the character label
    """
    processed_dir = Path(processed_dir)

    # NOTE (added): the old code only looked for *_metadata.csv, which does NOT match the merged
    # "metadata.csv" that the updated preprocess.py writes, so it always said "no metadata found".
    merged_images, merged_meta = processed_dir / "images.npy", processed_dir / "metadata.csv"
    if merged_images.exists() and merged_meta.exists():
        pairs = [(merged_images, merged_meta)]
    else:
        pairs = [(processed_dir / mf.name.replace("_metadata.csv", "_images.npy"), mf)
                 for mf in sorted(processed_dir.glob("*_metadata.csv"))]
    if not pairs:
        raise FileNotFoundError(f"no images.npy / metadata.csv in {processed_dir}. Run preprocess.py on some pages first.")

    all_images, all_meta = [], []
    for img_file, mf in pairs:
        images = np.load(img_file)

        # dtype=str matters: otherwise pandas turns the label "5" into the number 5
        meta = pd.read_csv(mf, dtype={"writer": str, "page": str, "label": str}, keep_default_na=False)

        # safety check: one metadata row per image, else labels would be misaligned
        if len(images) != len(meta):
            raise ValueError(f"{mf.name}: {len(images)} images but {len(meta)} metadata rows")

        all_images.append(images)
        all_meta.append(meta)

    X = np.concatenate(all_images).reshape(-1, 784).astype(np.float32)   # flatten 28x28 -> 784
    meta = pd.concat(all_meta, ignore_index=True)
    meta["y_char"] = meta["label"].map(CHAR_TO_INDEX)

    if meta["y_char"].isna().any():
        bad = meta.loc[meta["y_char"].isna(), "label"].unique()
        raise ValueError(f"labels outside 0-9/A-Z found: {bad}")
    meta["y_char"] = meta["y_char"].astype(int)
    return X, meta

# SPLITS (the proposal says: be careful, keep the test honest)
def split_by_writer(X, y, meta, test_fraction=0.25, seed=SEED):
    """
    CHARACTER RECOGNITION split: some writers are NEVER seen in training.
    If we mixed one writer's characters into both train and test, the model
    could just memorise that person's style and the score would look
    better than it really is. Holding out whole writers measures real
    generalization.
    """
    writers = np.array(sorted(meta["writer"].unique()))
    if len(writers) < 2:
        print("WARNING: only 1 writer so far -> falling back to a random split. "
              "Collect more writers before trusting the numbers.")
        return _random_split(X, y, test_fraction, seed)

    rng = np.random.default_rng(seed)
    rng.shuffle(writers)
    n_test = max(1, int(round(len(writers) * test_fraction)))   # at least 1 writer held out
    test_writers = writers[:n_test]
    is_test = meta["writer"].isin(test_writers).to_numpy()
    print(f"held-out test writers: {list(test_writers)}")
    return X[~is_test], y[~is_test], X[is_test], y[is_test], meta[is_test].reset_index(drop=True)


def split_by_page(X, y, meta, seed=SEED):
    """
    WRITER IDENTIFICATION split: train and test use DIFFERENT PAGES of the same
    writer (so the model can't just memorise one page).
    For every writer we hold out one page. If a writer has only ONE page, we
    hold out 25% of that page's characters (and warn, because that is weaker).
    """
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(meta), dtype=bool)

    for writer, group in meta.groupby("writer"):
        pages = sorted(group["page"].unique())
        if len(pages) >= 2:
            held = pages[-1]                                    # last page -> test
            is_test[(meta["page"] == held).to_numpy()] = True
        else:
            print(f"WARNING: writer '{writer}' has only 1 page -> random 25% of its characters go to test")
            idx = group.index.to_numpy()
            pick = rng.choice(idx, size=max(1, len(idx) // 4), replace=False)
            is_test[pick] = True

    return X[~is_test], y[~is_test], X[is_test], y[is_test], meta[is_test].reset_index(drop=True)


def _random_split(X, y, test_fraction, seed):
    """plain random split (fallback only)"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_test = max(1, int(len(X) * test_fraction))
    test, train = order[:n_test], order[n_test:]
    return X[train], y[train], X[test], y[test], None


# ============================================================================
# ONE FUNCTION TO RULE THEM ALL
# ============================================================================
def get_task_data(task):
    """
    task = "mnist"   -> MNIST (proves the engine works)
    task = "chars"   -> our data, label = character (36 classes)
    task = "writers" -> our data, label = writer name (one class per writer)

    Returns: X_train, y_train, X_test, y_test, info
    info is a dict with: num_classes, class_names, meta_test (None for mnist)
    """
    if task == "mnist":
        Xtr, ytr, Xte, yte = load_mnist()
        info = {"num_classes": 10, "class_names": [str(d) for d in range(10)], "meta_test": None}
        return Xtr, ytr, Xte, yte, info

    X, meta = load_own_data()

    if task == "chars":
        y = meta["y_char"].to_numpy()
        Xtr, ytr, Xte, yte, meta_te = split_by_writer(X, y, meta)
        # always 36 outputs so the network shape never depends on which chars happen to be in the data
        info = {"num_classes": 36, "class_names": list(CHARS), "meta_test": meta_te}
        return Xtr, ytr, Xte, yte, info

    if task == "writers":
        names = sorted(meta["writer"].unique())
        y = meta["writer"].map({n: i for i, n in enumerate(names)}).to_numpy()
        Xtr, ytr, Xte, yte, meta_te = split_by_page(X, y, meta)
        info = {"num_classes": len(names), "class_names": names, "meta_test": meta_te}
        return Xtr, ytr, Xte, yte, info

    raise ValueError("task must be 'mnist', 'chars' or 'writers'")


if __name__ == "__main__":
    # quick self-check:  python load_data.py
    for t in ["mnist", "chars", "writers"]:
        try:
            Xtr, ytr, Xte, yte, info = get_task_data(t)
            print(f"{t}: train {Xtr.shape}, test {Xte.shape}, classes {info['num_classes']}")
        except Exception as e:
            print(f"{t}: not ready yet -> {e}")
