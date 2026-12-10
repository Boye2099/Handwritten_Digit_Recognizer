"""Train the model once (on your laptop or in Colab) and save digit_model.joblib.
Then commit that file to GitHub. Render only loads it, it never trains.

    pip install -r requirements.txt
    python train.py
"""
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

RNG = np.random.default_rng(42)


def load_training_data():
    """MNIST, 60k train / 10k test, pixels scaled to 0-1.
    If you load MNIST another way (Kaggle CSV, Keras, local file), replace the
    body of this function. Just return X (n, 784) scaled 0-1, and y (n,)."""
    from sklearn.datasets import fetch_openml
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X = X.astype(np.float32) / 255.0
    y = y.astype(int)
    return X[:60000], y[:60000], X[60000:], y[60000:]


def augment_shifts(X, y, n=30000, max_shift=3):
    idx = RNG.choice(len(X), size=min(n, len(X)), replace=False)
    out = np.empty((len(idx), 784), dtype=np.float32)
    for k, i in enumerate(idx):
        dy, dx = RNG.integers(-max_shift, max_shift + 1, size=2)
        out[k] = np.roll(X[i].reshape(28, 28), (dy, dx), axis=(0, 1)).ravel()
    return np.vstack([X, out]), np.concatenate([y, y[idx]])


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_training_data()
    Xaug, yaug = augment_shifts(Xtr, ytr)
    model = MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                          max_iter=40, random_state=42)
    model.fit(Xaug, yaug)
    print("Test accuracy: %.4f" % accuracy_score(yte, model.predict(Xte)))
    joblib.dump(model, "digit_model.joblib", compress=3)
    print("Saved digit_model.joblib")
