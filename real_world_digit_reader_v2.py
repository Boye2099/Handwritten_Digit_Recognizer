# Real-World Handwritten Digit Reader (scikit-learn only, no deep-learning framework)
#
# Trains on MNIST (70k images, 28x28) with shift augmentation, then reads digits
# AND multi-digit numbers from your own photo/scan:
#   photo -> clean ink -> find each digit -> MNIST-style 28x28 -> neural net -> number
#
# Colab: paste each "# %%" block into its own cell (or upload and `%run` this file).
# Local: python real_world_digit_reader.py my_photo.jpg
# First run trains for ~1-3 min and saves digit_model.joblib; later runs load it.

# %% Cell 1: Imports & settings
import os, sys, io, time, gzip, zipfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import joblib
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

RNG = np.random.default_rng(42)
MODEL_PATH = "digit_model.joblib"
LOW_CONF = 0.70          # predictions below this are flagged in red
MAX_TRAIN = 120000       # cap on training images (keeps training to a few minutes)

# %% Cell 2: Load training data (MNIST via OpenML)
MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist_npz(path="mnist.npz"):
    """Plain NumPy file (no TensorFlow needed). Downloads it if not present.
    You can also upload mnist.npz to Colab yourself and it will be used."""
    if not os.path.exists(path):
        import urllib.request
        print("Downloading", MNIST_NPZ_URL)
        urllib.request.urlretrieve(MNIST_NPZ_URL, path)
    with np.load(path) as d:
        f = lambda a: a.reshape(len(a), -1).astype(np.float32) / 255.0
        return (f(d["x_train"]), d["y_train"].astype(int),
                f(d["x_test"]), d["y_test"].astype(int))


def load_emnist_digits():
    """EMNIST Digits (240k train / 40k test, 500+ writers, same 28x28 format).
    Looks for the 4 'emnist-digits-*-idx*-ubyte.gz' files (or gzip.zip) in the
    current folder. Raises FileNotFoundError if they are not there."""
    names = {k: f"emnist-digits-{k}-idx{3 if 'images' in k else 1}-ubyte.gz"
             for k in ["train-images", "train-labels", "test-images", "test-labels"]}
    def read(fname):
        if os.path.exists(fname):
            return gzip.open(fname).read()
        if os.path.exists("gzip.zip"):
            with zipfile.ZipFile("gzip.zip") as z:
                for m in z.namelist():
                    if m.endswith(fname):
                        return gzip.decompress(z.read(m))
        raise FileNotFoundError(fname)
    def images(raw):   # EMNIST files store each image transposed -> .T makes it upright
        a = np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)
        return (a.transpose(0, 2, 1).reshape(len(a), -1).astype(np.float32) / 255.0)
    def labels(raw):
        return np.frombuffer(raw, np.uint8, offset=8).astype(int)
    return (images(read(names["train-images"])), labels(read(names["train-labels"])),
            images(read(names["test-images"])), labels(read(names["test-labels"])))


def load_training_data():
    """Pixels scaled to 0-1. Order tried:
    (1) EMNIST digit files, only if you placed them in this folder (optional);
    (2) MNIST from mnist.npz (file or download);
    (3) MNIST from OpenML (data_id=554);
    (4) a tiny upscaled sklearn digits set ONLY if there's no internet (testing)."""
    try:
        return (*load_emnist_digits(), "EMNIST-digits")
    except FileNotFoundError:
        print("EMNIST digits files not found; trying MNIST (see README).")
    try:
        return (*load_mnist_npz(), "MNIST")
    except Exception as e:
        print("mnist.npz not available (%s); trying OpenML..." % type(e).__name__)
    try:
        from sklearn.datasets import fetch_openml
        # data_id=554 is MNIST on OpenML (same file as .../dataset_554.arff);
        # asking by ID skips the name lookup that sometimes fails.
        X, y = fetch_openml(data_id=554, return_X_y=True, as_frame=False)
        X = X.astype(np.float32) / 255.0
        y = y.astype(int)
        return X[:60000], y[:60000], X[60000:], y[60000:], "MNIST"
    except Exception as e:
        print("WARNING: could not download MNIST (%s)." % type(e).__name__)
        print("Using the small 8x8 digits set instead. Accuracy on real "
              "handwriting will be poor. Get internet access and rerun.")
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        d = load_digits()
        imgs = []
        for im in d.images:
            small = Image.fromarray((im / 16 * 255).astype(np.uint8))
            small = np.array(small.resize((20, 20), Image.LANCZOS))
            imgs.append(np.pad(small, 4))
        X = np.array(imgs, dtype=np.float32).reshape(len(imgs), -1) / 255.0
        Xtr, Xte, ytr, yte = train_test_split(X, d.target, test_size=0.2,
                                              stratify=d.target, random_state=42)
        return Xtr, ytr, Xte, yte, "digits-fallback"


def augment(X, y, n=40000):
    """Extra training copies that are shifted, slightly rotated, rescaled and
    made thicker/thinner, like real handwriting photos."""
    idx = RNG.choice(len(X), size=min(n, len(X)), replace=False)
    out = np.empty((len(idx), 784), dtype=np.float32)
    center = np.array([13.5, 13.5])
    for k, i in enumerate(idx):
        ang = np.deg2rad(RNG.uniform(-12, 12))
        sc = RNG.uniform(0.85, 1.15)
        c, s_ = np.cos(ang), np.sin(ang)
        M = np.array([[c, -s_], [s_, c]]) / sc
        offset = center - M @ center + RNG.uniform(-2.5, 2.5, 2)
        img = ndi.affine_transform(X[i].reshape(28, 28), M, offset=offset, order=1)
        r = RNG.random()
        if r < 0.25:
            img = ndi.grey_dilation(img, size=(2, 2))     # thicker pen
        elif r < 0.40:
            img = ndi.grey_erosion(img, size=(2, 2))      # thinner pen
        out[k] = np.clip(img, 0, 1).ravel()
    return np.vstack([X, out]), np.concatenate([y, y[idx]])


# %% Cell 3: Train (or load) the model, then evaluate on the held-out test set
print("=== STEP 1 of 2: TRAINING (runs first; nothing is read until it finishes) ===")
t0 = time.time()
Xtr, ytr, Xte, yte, source = load_training_data()
print(f"Data source: {source} | train {Xtr.shape} | test {Xte.shape}")

FORCE_RETRAIN = False     # set True to ignore any saved model and train again
MODEL_VERSION = 2         # bump when training changes, so old models are not reused

saved = None
if os.path.exists(MODEL_PATH) and not FORCE_RETRAIN:
    try:
        saved = joblib.load(MODEL_PATH)
    except Exception:
        saved = None
if (isinstance(saved, dict) and saved.get("source") == source
        and saved.get("version") == MODEL_VERSION):
    model = saved["model"]
    print(f"Loaded saved model (trained on {source}).")
else:
    if saved is not None:
        print("Saved model is from a different dataset/version -> retraining.")
    if len(Xtr) > MAX_TRAIN:                        # keep training time reasonable
        keep = RNG.choice(len(Xtr), MAX_TRAIN, replace=False)
        Xtr, ytr = Xtr[keep], ytr[keep]
    Xaug, yaug = augment(Xtr, ytr)
    model = MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                          n_iter_no_change=5, max_iter=60, random_state=42)
    model.fit(Xaug, yaug)               # input pixels are already 0-1 scaled
    print(f"Trained on {len(Xaug)} samples in {time.time() - t0:.0f} s")
    if source != "digits-fallback":     # never save the weak stand-in model
        joblib.dump({"model": model, "source": source,
                     "version": MODEL_VERSION}, MODEL_PATH)
        print("Saved to", MODEL_PATH)

pred_te = model.predict(Xte)
test_acc = accuracy_score(yte, pred_te)
print(f"\nTest accuracy ({source}): {test_acc:.4f}\n")
if source == "digits-fallback" or test_acc < 0.95:
    print("!!! WARNING: this model is NOT trained on real MNIST (or is weak). "
          "Expect many mistakes on real handwriting. Fix the download, then "
          "set FORCE_RETRAIN = True and rerun. !!!\n")
print(classification_report(yte, pred_te, digits=3))
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(yte, pred_te, cmap="Blues", ax=ax,
                                        colorbar=False)
ax.set_title(f"Confusion Matrix ({source})")
plt.show()

print("\n=== STEP 1 DONE: model trained and saved. Now STEP 2: reading handwriting ===")
if "--train" in sys.argv:        # python script.py --train   (train only, then stop)
    sys.exit("Training finished. Run again without --train to read photos.")

# %% Cell 4: Preprocessing, turn a photo into clean ink
def otsu(gray):
    """Otsu threshold: best split between 'paper' and 'ink' brightness."""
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
    """Return a float array (0-255) where ink is BRIGHT and background is 0,
    whether the photo is dark ink on paper or chalk on a blackboard."""
    img = ImageOps.exif_transpose(img).convert("L")      # fix phone rotation
    if max(img.size) > 1200:                             # keep it fast
        s = 1200 / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    g = np.array(img, dtype=np.float32)
    g = ndi.gaussian_filter(g, 1.0)                      # light denoise

    # Remove uneven lighting/shadows. The window must be much wider than a pen
    # stroke so thick strokes are never mistaken for background.
    win = max(31, int(0.3 * max(g.shape)) | 1)
    if (g > otsu(g)).mean() > 0.5:                       # dark ink on light paper
        g = ndi.grey_closing(g, size=(win, win)) - g     # paper estimate - pixel
    else:                                                # light ink on dark board
        g = g - ndi.grey_opening(g, size=(win, win))
    g = np.clip(g, 0, None)
    g = g / (np.percentile(g, 99.5) + 1e-6) * 255
    g = np.clip(g, 0, 255)
    t2 = otsu(g.astype(np.uint8))
    return np.where(g > t2, g, 0.0)

# %% Cell 5: Segmentation + MNIST-style normalization
def find_digit_boxes(ink):
    """Find one box per digit, ordered left to right.
    Limitation: digits that physically touch are treated as one."""
    mask = ink > 0
    k = max(3, int(0.008 * max(mask.shape)))
    joined = ndi.binary_dilation(mask, structure=np.ones((k, k)))  # bridge gaps
    lab, _ = ndi.label(joined)
    boxes = []
    for sl in ndi.find_objects(lab):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        boxes.append([x0, y0, x1, y1])
    if not boxes:
        return []
    hmax = max(b[3] - b[1] for b in boxes)
    boxes = [b for b in boxes if (b[3] - b[1]) >= 0.3 * hmax]   # drop specks/noise
    boxes.sort(key=lambda b: b[0])
    merged = [boxes[0]]                      # merge pieces stacked on same x range
    for b in boxes[1:]:
        m = merged[-1]
        overlap = min(m[2], b[2]) - max(m[0], b[0])
        if overlap > 0.5 * min(m[2] - m[0], b[2] - b[0]):
            merged[-1] = [min(m[0], b[0]), min(m[1], b[1]),
                          max(m[2], b[2]), max(m[3], b[3])]
        else:
            merged.append(b)
    return merged


def normalize_digit(ink, box):
    """Crop -> fix stroke thickness -> fit in 20x20 keeping aspect ratio ->
    paste into 28x28 and center by center of mass (exactly how MNIST was made)."""
    x0, y0, x1, y1 = box
    crop = ink[y0:y1, x0:x1]
    h, w = crop.shape
    dt = ndi.distance_transform_edt(crop > 0)
    stroke = 2 * np.percentile(dt[crop > 0], 75) if (crop > 0).any() else 1
    target = max(h, w) / 9.0                     # MNIST strokes ~ 1/9 of digit size
    if stroke < target:                          # too thin -> thicken to target
        k = min(int(round((target - stroke) / 2)), 30)
        grow = True
    elif stroke > 2.0 * target:                  # very thick marker -> thin gently
        k = min(int(round((stroke - 1.5 * target) / 2)), 30)
        grow = False
    else:
        k = 0                                    # already in a good range
    if k > 0:
        size = (2 * k + 1, 2 * k + 1)
        crop = (ndi.grey_dilation(crop, size=size) if grow
                else ndi.grey_erosion(crop, size=size))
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

# %% Cell 6: The reader, image in, number out
def read_number(img, show=True):
    """img: PIL image (photo, scan or screenshot). Returns (text, confidences)."""
    if "model" not in globals():
        raise RuntimeError("Train first: run Cell 3 before reading images.")
    ink = to_ink(img)
    boxes = find_digit_boxes(ink)
    if not boxes:
        print("No digits found. Try a clearer photo: dark pen on plain paper, good light.")
        return "", []
    batch = np.stack([normalize_digit(ink, b) for b in boxes])
    proba = model.predict_proba(batch.reshape(len(batch), -1))
    digits, conf = proba.argmax(1), proba.max(1)
    text = "".join(str(d) for d in digits)

    if show:
        n = len(boxes)
        fig = plt.figure(figsize=(max(7, 1.3 * n), 5.2))
        ax = fig.add_subplot(2, 1, 1)
        ax.imshow(ink, cmap="gray")
        for b, c in zip(boxes, conf):
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                         fill=False, lw=2, ec="lime" if c >= LOW_CONF else "red"))
        ax.set_title(f"Reading: {text}", fontsize=16)
        ax.axis("off")
        for i in range(n):
            a = fig.add_subplot(2, n, n + i + 1)
            a.imshow(batch[i], cmap="gray")
            a.set_title(f"{digits[i]}\n{conf[i]:.0%}", fontsize=10,
                        color="black" if conf[i] >= LOW_CONF else "red")
            a.axis("off")
        plt.tight_layout()
        plt.show()
    for i, (d, c) in enumerate(zip(digits, conf)):
        flag = "" if c >= LOW_CONF else "  <-- low confidence, check this one"
        print(f"digit {i + 1}: {d} ({c:.1%}){flag}")
    return text, conf


def make_demo_photo(seq="2026"):
    """Fake 'phone photo' of a handwritten number: MNIST digits enlarged and
    placed on shaded, noisy, slightly rotated paper."""
    picks = []
    for ch in seq:
        pool = np.where(yte == int(ch))[0]
        picks.append(Xte[RNG.choice(pool)].reshape(28, 28))
    size, gap = 140, 30
    W, H = len(seq) * (size + gap) + 60, size + 120
    ink = np.zeros((H, W), dtype=np.float32)
    for i, d in enumerate(picks):
        big = np.array(Image.fromarray((d * 255).astype(np.uint8)).resize(
            (size, size), Image.BICUBIC), dtype=np.float32) / 255
        x = 30 + i * (size + gap)
        y = 60 + int(RNG.integers(-12, 13))
        ink[y:y + size, x:x + size] = np.maximum(ink[y:y + size, x:x + size], big)
    shade = np.linspace(0, 35, W)[None, :] * np.ones((H, 1))     # uneven lighting
    paper = 235 - shade + RNG.normal(0, 6, (H, W))
    photo = np.clip(paper - 190 * ink, 0, 255).astype(np.uint8)
    return Image.fromarray(photo).rotate(4, fillcolor=200, resample=Image.BICUBIC)

# %% Cell 7: Try it
# (a) Self-test on a fake photo
demo = make_demo_photo("2026")
plt.imshow(demo, cmap="gray"); plt.axis("off"); plt.title("Demo input"); plt.show()
read_number(demo)

# (b) YOUR handwriting
def upload_and_read():
    """Colab: pick image files from your computer/phone."""
    from google.colab import files
    for name, data in files.upload().items():
        print("\n===", name, "===")
        read_number(Image.open(io.BytesIO(data)))

img_args = [a for a in sys.argv[1:] if os.path.isfile(a)
            and a.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))]
if img_args:                                   # local: python script.py photo.jpg
    for p in img_args:
        print("\n===", p, "===")
        read_number(Image.open(p))
elif "google.colab" in sys.modules:            # Colab: opens the upload button
    upload_and_read()
