"""Core digit-reading pipeline. Uses only numpy, scipy and Pillow, so it runs
fast on Render. The model is stored as plain weights (digit_model.npz), so there
are no scikit-learn version problems."""
import os, io, base64
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "digit_model.npz")
LOW_CONF = 0.70          # predictions below this are flagged in red


class NumpyMLP:
    """The trained network (784-256-128-10), run with plain numpy."""
    def __init__(self, path):
        d = np.load(path)
        n = int(d["n_layers"])
        self.W = [d["W%d" % i].astype(np.float32) for i in range(n)]
        self.b = [d["b%d" % i].astype(np.float32) for i in range(n)]

    def predict_proba(self, X):
        h = X.astype(np.float32)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.maximum(h @ W + b, 0)                 # ReLU
        z = h @ self.W[-1] + self.b[-1]
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)          # softmax


_model = None
def model_available():
    return os.path.exists(MODEL_PATH)

def get_model():
    global _model
    if _model is None:
        _model = NumpyMLP(MODEL_PATH)
    return _model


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
    """Float array (0-255): ink is BRIGHT, background is 0."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):                  # flatten transparency onto white
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("L")
    if max(img.size) > 1200:
        s = 1200 / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    g = np.array(img, dtype=np.float32)
    g = ndi.gaussian_filter(g, 1.0)
    win = max(31, int(0.3 * max(g.shape)) | 1)
    if (g > otsu(g)).mean() > 0.5:                       # dark ink on light paper
        g = ndi.grey_closing(g, size=(win, win)) - g
    else:                                                # light ink on dark board
        g = g - ndi.grey_opening(g, size=(win, win))
    g = np.clip(g, 0, None)
    g = g / (np.percentile(g, 99.5) + 1e-6) * 255
    g = np.clip(g, 0, 255)
    t2 = otsu(g.astype(np.uint8))
    return np.where(g > t2, g, 0.0)


def find_digit_boxes(ink):
    """One box per digit, ordered left to right. Touching digits count as one."""
    mask = ink > 0
    k = max(3, int(0.008 * max(mask.shape)))
    joined = ndi.binary_dilation(mask, structure=np.ones((k, k)))
    lab, _ = ndi.label(joined)
    boxes = []
    for sl in ndi.find_objects(lab):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        boxes.append([x0, y0, x1, y1])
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
            merged[-1] = [min(m[0], b[0]), min(m[1], b[1]),
                          max(m[2], b[2]), max(m[3], b[3])]
        else:
            merged.append(b)
    return merged


def normalize_digit(ink, box):
    """Crop, fix stroke thickness, fit 20x20, center in 28x28 (MNIST style)."""
    x0, y0, x1, y1 = box
    crop = ink[y0:y1, x0:x1]
    h, w = crop.shape
    dt = ndi.distance_transform_edt(crop > 0)
    stroke = 2 * np.percentile(dt[crop > 0], 75) if (crop > 0).any() else 1
    target = max(h, w) / 9.0
    if stroke < target:
        k = min(int(round((target - stroke) / 2)), 30)
        grow = True
    elif stroke > 2.0 * target:
        k = min(int(round((stroke - 1.5 * target) / 2)), 30)
        grow = False
    else:
        k = 0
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


def read_image(img):
    """PIL image in, dict out: text, per-digit confidence, annotated image."""
    ink = to_ink(img)
    boxes = find_digit_boxes(ink)
    if not boxes:
        return None
    batch = np.stack([normalize_digit(ink, b) for b in boxes])
    proba = get_model().predict_proba(batch.reshape(len(batch), -1))
    digits, conf = proba.argmax(1), proba.max(1)

    view = Image.fromarray(np.clip(ink, 0, 255).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(view)
    width = max(2, view.width // 250)
    for b, c in zip(boxes, conf):
        draw.rectangle(b, outline=(0, 200, 0) if c >= LOW_CONF else (230, 40, 40),
                       width=width)
    buf = io.BytesIO()
    view.save(buf, format="PNG")
    return {
        "text": "".join(str(d) for d in digits),
        "digits": [{"digit": int(d), "confidence": round(float(c), 3),
                    "low": bool(c < LOW_CONF)} for d, c in zip(digits, conf)],
        "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
    }
