"""Core logic: data, training, preprocessing, segmentation, reading."""
import os, time
import numpy as np
import joblib
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage as ndi
from sklearn.neural_network import MLPClassifier

RNG = np.random.default_rng(42)
MODEL_PATH = "digit_model.joblib"
LOW_CONF = 0.70
MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


# ---------------------------------------------------------------- data
def load_mnist(path="mnist.npz"):
    try:
        if not os.path.exists(path):
            import urllib.request
            print("Downloading", MNIST_NPZ_URL)
            urllib.request.urlretrieve(MNIST_NPZ_URL, path)
        with np.load(path) as d:
            f = lambda a: a.reshape(len(a), -1).astype(np.float32) / 255.0
            return f(d["x_train"]), d["y_train"].astype(int), f(d["x_test"]), d["y_test"].astype(int)
    except Exception as e:
        print("mnist.npz failed (%s); trying OpenML..." % type(e).__name__)
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml(data_id=554, return_X_y=True, as_frame=False)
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


# ------------------------------------------------------------ training
def train_model():
    t0 = time.time()
    Xtr, ytr, Xte, yte = load_mnist()
    Xaug, yaug = augment_shifts(Xtr, ytr)
    model = MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                          max_iter=40, random_state=42)
    model.fit(Xaug, yaug)
    print(f"Trained on {len(Xaug)} samples in {time.time() - t0:.0f}s | "
          f"test accuracy {model.score(Xte, yte):.4f}")
    joblib.dump(model, MODEL_PATH)
    return model


def get_model():
    """Load the saved model; train one if missing or incompatible."""
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            print("Could not load saved model (%s); retraining." % type(e).__name__)
    return train_model()


# ------------------------------------------------------- preprocessing
def otsu(gray):
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total, sum_all = gray.size, float(np.dot(np.arange(256), hist))
    wB = sumB = best = 0.0
    thr = 0
    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += t * hist[t]
        var = wB * wF * (sumB / wB - (sum_all - sumB) / wF) ** 2
        if var > best:
            best, thr = var, t
    return thr


def to_ink(img):
    """Ink BRIGHT, background 0, for dark-on-light or light-on-dark photos."""
    img = ImageOps.exif_transpose(img).convert("L")
    if max(img.size) > 1200:
        s = 1200 / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    g = np.array(img, dtype=np.float32)
    g = ndi.gaussian_filter(g, 1.0)
    win = max(31, int(0.3 * max(g.shape)) | 1)
    if (g > otsu(g)).mean() > 0.5:
        g = ndi.grey_closing(g, size=(win, win)) - g
    else:
        g = g - ndi.grey_opening(g, size=(win, win))
    g = np.clip(g, 0, None)
    g = g / (np.percentile(g, 99.5) + 1e-6) * 255
    g = np.clip(g, 0, 255)
    t2 = otsu(g.astype(np.uint8))
    return np.where(g > t2, g, 0.0)


# -------------------------------------------------------- segmentation
def find_digit_boxes(ink):
    mask = ink > 0
    k = max(3, int(0.008 * max(mask.shape)))
    joined = ndi.binary_dilation(mask, structure=np.ones((k, k)))
    lab, _ = ndi.label(joined)
    boxes = []
    for sl in ndi.find_objects(lab):
        boxes.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop])
    if not boxes:
        return []
    hmax = max(b[3] - b[1] for b in boxes)
    boxes = [b for b in boxes if (b[3] - b[1]) >= 0.3 * hmax]
    boxes.sort(key=lambda b: b[0])
    merged = [boxes[0]]
    for b in boxes[1:]:
        m = merged[-1]
        overlap = min(m[2], b[2]) - max(m[0], b[0])
        if overlap > 0.5 * min(m[2] - m[0], b[2] - b[0]):
            merged[-1] = [min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])]
        else:
            merged.append(b)
    return merged


def normalize_digit(ink, box):
    x0, y0, x1, y1 = box
    crop = ink[y0:y1, x0:x1]
    h, w = crop.shape
    dt = ndi.distance_transform_edt(crop > 0)
    stroke = 2 * np.percentile(dt[crop > 0], 75) if (crop > 0).any() else 1
    target = max(h, w) / 9.0
    if stroke < target:
        k, grow = min(int(round((target - stroke) / 2)), 30), True
    elif stroke > 2.0 * target:
        k, grow = min(int(round((stroke - 1.5 * target) / 2)), 30), False
    else:
        k, grow = 0, True
    if k > 0:
        size = (2 * k + 1, 2 * k + 1)
        crop = ndi.grey_dilation(crop, size=size) if grow else ndi.grey_erosion(crop, size=size)
    crop = np.pad(crop, 2)
    h, w = crop.shape
    s = 20.0 / max(h, w)
    small = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize(
        (max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - small.height) // 2, (28 - small.width) // 2
    canvas[oy:oy + small.height, ox:ox + small.width] = np.array(small)
    if canvas.sum() > 0:
        cy, cx = ndi.center_of_mass(canvas)
        canvas = ndi.shift(canvas, (13.5 - cy, 13.5 - cx), order=1)
    canvas = np.clip(canvas, 0, 255)
    return canvas / (canvas.max() + 1e-6)


# ------------------------------------------------------------- reading
def read_digits(img, model):
    """Returns dict with text, digits, conf, tiles (28x28), annotated image."""
    ink = to_ink(img)
    boxes = find_digit_boxes(ink)
    if not boxes:
        return None
    batch = np.stack([normalize_digit(ink, b) for b in boxes])
    proba = model.predict_proba(batch.reshape(len(batch), -1))
    digits, conf = proba.argmax(1), proba.max(1)

    rgb = Image.fromarray(np.stack([ink.astype(np.uint8)] * 3, axis=-1))
    draw = ImageDraw.Draw(rgb)
    lw = max(2, int(0.004 * max(rgb.size)))
    for b, c in zip(boxes, conf):
        draw.rectangle(b, outline=(0, 255, 0) if c >= LOW_CONF else (255, 60, 60), width=lw)

    tiles = [Image.fromarray((t * 255).astype(np.uint8)).resize((112, 112), Image.NEAREST)
             for t in batch]
    return dict(text="".join(str(d) for d in digits), digits=digits,
                conf=conf, tiles=tiles, annotated=rgb)
