"""Train the digit model on your LOCAL MNIST files. Run this on your own computer.

    pip install -r requirements-train.txt
    python train.py                    # looks for MNIST in this folder and common subfolders
    python train.py path/to/mnist      # or give the folder that holds your MNIST files

Supported local formats (any one is enough):
  1. CSV   : mnist_train.csv + mnist_test.csv (label in the first column), or train.csv alone
  2. IDX   : train-images-idx3-ubyte, train-labels-idx1-ubyte, t10k-... (.gz is fine)
  3. NPZ   : mnist.npz with x_train, y_train, x_test, y_test (the Keras file)

Output: digit_model.npz  (upload this file to GitHub, next to app.py)
"""
import os, sys, gzip, struct
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

RNG = np.random.default_rng(42)


# ---------- reading local MNIST ----------
def list_files(roots, depth=3):
    found = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        base = root.rstrip(os.sep).count(os.sep)
        for dp, dn, fn in os.walk(root):
            if dp.count(os.sep) - base >= depth:
                dn[:] = []
            if any(skip in dp for skip in (".git", "__pycache__", "site-packages")):
                continue
            found += [os.path.join(dp, f) for f in fn]
    return sorted(set(found))


def read_idx(path):
    op = gzip.open if path.lower().endswith(".gz") else open
    with op(path, "rb") as f:
        data = f.read()
    magic = struct.unpack(">I", data[:4])[0]
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def read_csv(path):
    with open(path, "r") as f:
        first = f.readline().strip().split(",")[0]
    has_header = not first.lstrip("-").isdigit()
    try:
        import pandas as pd
        arr = pd.read_csv(path, header=0 if has_header else None, dtype=np.uint8).values
    except ImportError:
        arr = np.loadtxt(path, delimiter=",", skiprows=1 if has_header else 0,
                         dtype=np.uint8)
    return arr


def split_csv(arr):
    """Return (X, y) or None if the CSV has no labels (like Kaggle's test.csv)."""
    if arr.shape[1] == 785:
        return arr[:, 1:], arr[:, 0]
    return None


def load_local_mnist(folder=None):
    roots = ([folder] if folder else []) + [".", "mnist", "MNIST", "data", "dataset",
                                            "archive", "datasets"]
    files = list_files(roots)
    low = {p: os.path.basename(p).lower() for p in files}

    # 1) NPZ (Keras)
    for p, n in low.items():
        if n.endswith(".npz") and "digit_model" not in n:
            d = np.load(p)
            if all(k in d for k in ("x_train", "y_train", "x_test", "y_test")):
                print("Found NPZ:", p)
                return d["x_train"].reshape(-1, 784), d["y_train"], \
                       d["x_test"].reshape(-1, 784), d["y_test"]

    # 2) IDX
    def pick(*words, no=()):
        for p, n in low.items():
            if all(w in n for w in words) and not any(x in n for x in no) \
               and (("idx" in n) or n.endswith("ubyte") or n.endswith("ubyte.gz")):
                return p
    tri = pick("train", "image"); trl = pick("train", "label")
    tei = pick("t10k", "image") or pick("test", "image")
    tel = pick("t10k", "label") or pick("test", "label")
    if tri and trl and tei and tel:
        print("Found IDX files in:", os.path.dirname(tri) or ".")
        return (read_idx(tri).reshape(-1, 784), read_idx(trl),
                read_idx(tei).reshape(-1, 784), read_idx(tel))

    # 3) CSV
    csvs = [p for p, n in low.items() if n.endswith(".csv")]
    labelled = {}
    for p in csvs:
        try:
            r = split_csv(read_csv(p))
        except Exception:
            continue
        if r is not None:
            labelled[p] = r
    if labelled:
        tr = [p for p in labelled if "train" in low[p]]
        te = [p for p in labelled if "test" in low[p] or "t10k" in low[p]]
        if tr and te:
            print("Found CSV:", tr[0], "and", te[0])
            return labelled[tr[0]][0], labelled[tr[0]][1], labelled[te[0]][0], labelled[te[0]][1]
        p = max(labelled, key=lambda q: len(labelled[q][1]))
        print("Found a single CSV:", p, "(holding out 15% for testing)")
        X, y = labelled[p]
        idx = RNG.permutation(len(X)); cut = int(len(X) * 0.85)
        return X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]]
    return None


def load_training_data(folder=None):
    got = load_local_mnist(folder)
    if got is None:
        print("\nNo local MNIST files found. Put your MNIST CSV/IDX/NPZ files in this "
              "folder (or pass the folder: python train.py path/to/mnist).")
        print("Trying OpenML as a last resort (needs internet)...")
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        got = (X[:60000], y[:60000].astype(int), X[60000:], y[60000:].astype(int))
    Xtr, ytr, Xte, yte = got
    Xtr = Xtr.astype(np.float32).reshape(len(Xtr), -1) / 255.0
    Xte = Xte.astype(np.float32).reshape(len(Xte), -1) / 255.0
    ytr, yte = np.asarray(ytr).astype(int), np.asarray(yte).astype(int)
    assert Xtr.shape[1] == 784 and Xte.shape[1] == 784, "Images must be 28x28 (784 pixels)."
    assert 0 <= Xtr.max() <= 1.0 and set(np.unique(ytr)) <= set(range(10)), "Unexpected data."
    print("Train:", Xtr.shape, "Test:", Xte.shape)
    return Xtr, ytr, Xte, yte


def augment_shifts(X, y, n=30000, max_shift=3):
    idx = RNG.choice(len(X), size=min(n, len(X)), replace=False)
    out = np.empty((len(idx), 784), dtype=np.float32)
    for k, i in enumerate(idx):
        dy, dx = RNG.integers(-max_shift, max_shift + 1, size=2)
        out[k] = np.roll(X[i].reshape(28, 28), (dy, dx), axis=(0, 1)).ravel()
    return np.vstack([X, out]), np.concatenate([y, y[idx]])


def forward(Ws, bs, X):
    h = X
    for W, b in zip(Ws[:-1], bs[:-1]):
        h = np.maximum(h @ W + b, 0)
    return (h @ Ws[-1] + bs[-1]).argmax(1)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    Xtr, ytr, Xte, yte = load_training_data(folder)
    Xaug, yaug = augment_shifts(Xtr, ytr)
    print("Training on", len(Xaug), "images (this takes a few minutes)...")
    model = MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                          max_iter=40, random_state=42)
    model.fit(Xaug, yaug)
    acc = accuracy_score(yte, model.predict(Xte))
    print("Test accuracy: %.4f" % acc)

    # save plain weights, then prove the numpy version matches sklearn
    arrays = {"n_layers": np.array(len(model.coefs_))}
    for i, (W, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        arrays["W%d" % i] = W.astype(np.float32)
        arrays["b%d" % i] = b.astype(np.float32)
    np.savez_compressed("digit_model.npz", **arrays)
    d = np.load("digit_model.npz")
    Ws = [d["W%d" % i] for i in range(len(model.coefs_))]
    bs = [d["b%d" % i] for i in range(len(model.coefs_))]
    agree = (forward(Ws, bs, Xte) == model.predict(Xte)).mean()
    print("Saved digit_model.npz | matches sklearn on %.2f%% of test images" % (agree * 100))
    assert agree > 0.999, "Saved model does not match - do not upload it."
    print("\nDone. Upload digit_model.npz to your GitHub repo.")
