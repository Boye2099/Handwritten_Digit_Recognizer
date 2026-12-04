# 🔢 Handwritten Digit Recognizer

Read handwritten digits and multi-digit numbers from a **photo, scan or drawing**, using only **scikit-learn** (no TensorFlow, no PyTorch).

A neural network (`MLPClassifier`) is trained on MNIST, and a custom image pipeline makes real-world photos look like MNIST before they reach the network.

```
photo → clean ink → find each digit → MNIST-style 28×28 → neural net → number
```

## Features

- Reads **single digits and whole numbers** (e.g. `2026`) from one image
- Handles **shadows, uneven lighting, tilted phone photos**, dark-on-light and chalk-on-board
- **Confidence per digit**: green boxes are sure, red boxes (under 70%) say "check this one"
- Polished **web UI**: draw on a canvas, upload, drag and drop, or paste an image; dark mode; mobile friendly
- **Light install**: Flask is the only web dependency
- Saves the trained model, so later runs start instantly

## How it works: Train → Clean → Cut → Shape → Read

| Step | What happens |
|------|--------------|
| **1. Train** | An MLP (784 → 256 → 128 → 10) learns from 60,000 MNIST digits plus 30,000 randomly shifted copies, because real handwriting is never perfectly centered. |
| **2. Clean** | Convert to grayscale, blur noise, remove shadows (morphological closing/opening estimates the paper), then Otsu thresholding gives bright ink on black. |
| **3. Cut** | Dilate slightly so broken strokes join, label connected blobs, box each digit, drop specks, sort left to right, merge stacked pieces. |
| **4. Shape** | Fix stroke thickness, fit the digit into 20×20 keeping aspect ratio, paste into 28×28 and center by center of mass (the original MNIST recipe). |
| **5. Read** | Predict a probability for each class 0-9, take the highest, join the digits, and report confidence. |

The key idea: instead of retraining the network on photos, **make photos look like what the network already knows.**

## Project structure

```
.
├── app.py              # Flask web server + the UI (single file)
├── digit_core.py       # Core logic: data, training, cleaning, cutting, shaping, reading
├── train.py            # Trains the model and saves digit_model.joblib
├── requirements.txt    # Python dependencies
├── digit_model.joblib  # Trained model (created by train.py)
├── mnist.npz           # MNIST dataset (auto-downloaded, git-ignored)
├── .gitignore
└── README.md
```

### Functions in `digit_core.py`

| Function | Purpose |
|----------|---------|
| `load_mnist` | Loads `mnist.npz` (downloads it if missing), flattens to 784 values, scales to 0-1 |
| `augment_shifts` | Adds 30,000 randomly shifted training copies |
| `train_model` | Trains the MLP, prints test accuracy, saves the model |
| `get_model` | Loads the saved model, or trains one if missing/incompatible |
| `otsu` | Finds the best ink-versus-paper brightness cutoff |
| `to_ink` | Photo → bright ink on black, with shadows removed |
| `find_digit_boxes` | Locates one bounding box per digit, left to right |
| `normalize_digit` | Makes a cropped digit look like an MNIST image |
| `read_digits` | Full pipeline: image in, text, confidences and annotated image out |

## Quick start

**Requirements:** Python 3.9 or newer.

```bash
# 1. Get the code
git clone https://github.com/YOURNAME/digit-reader.git
cd digit-reader

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Train once (about 1-3 minutes, saves digit_model.joblib)
python train.py

# 5. Start the website
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

> On Windows, if `python` is not found, use `py` instead (`py -m pip install ...`, `py app.py`).

## Using the website

1. **Draw** digits left to right with gaps between them, or open **Upload photo** (drag and drop, click, or paste with `Ctrl+V`).
2. Press **Read number** (or `Ctrl+Enter`).
3. Read the result:
   - the big number is the final reading
   - each card shows what the network saw and its confidence
   - red cards are under 70% and worth double-checking
   - **Copy** puts the number on your clipboard

**Tips for best results:** dark pen on plain paper, good even light, a clear gap between digits.

## Using it in Google Colab

The website needs a local browser, so in Colab use the core directly:

```python
!git clone https://github.com/YOURNAME/digit-reader.git
%cd digit-reader

import io
from PIL import Image
from google.colab import files
import digit_core as dc

model = dc.get_model()          # loads digit_model.joblib or trains (1-3 min)
for name, data in files.upload().items():
    res = dc.read_digits(Image.open(io.BytesIO(data)).convert("RGB"), model)
    print(name, "->", res["text"] if res else "no digits found")
```

## Configuration

| Setting | Where | Default | Meaning |
|---------|-------|---------|---------|
| `LOW_CONF` | `digit_core.py` | `0.70` | Predictions below this are flagged red |
| `hidden_layer_sizes` | `train_model()` | `(256, 128)` | Network size |
| `max_iter` | `train_model()` | `40` | Maximum training epochs |
| `n` in `augment_shifts` | `digit_core.py` | `30000` | Number of shifted copies |
| `MAX_CONTENT_LENGTH` | `app.py` | 15 MB | Upload size limit |

## Accuracy

Around **98%** on the MNIST test set (`python train.py` prints the exact figure for your run). Accuracy on real photos is lower and depends on photo quality and handwriting style.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `No module named 'numpy'` (or scipy, flask...) | Run `python -m pip install -r requirements.txt`. Using `python -m pip` ensures the right Python is used. |
| MNIST download fails | Download `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` in a browser and save it as `mnist.npz` next to `train.py`. |
| Warning or error loading `digit_model.joblib` | Different scikit-learn version. The app retrains automatically, or delete the file and run `python train.py`. |
| "No digits found" | Use dark pen on plain paper, good light, and crop closer to the digits. |
| Two digits read as one | They are touching. Leave a visible gap between digits. |
| Port 5000 already in use | Change `port=5000` at the bottom of `app.py`. |

## Limitations

- **Touching digits** form a single blob and are read as one digit
- **Not supported:** minus signs, decimal points, letters, and other symbols
- **Unusual styles** (crossed 7s, open-top 4s) can be misread, which the confidence flag helps catch
- An MLP is less tolerant of style variation than a CNN. This is the trade-off for a scikit-learn-only project

## Tech stack

Python · scikit-learn (`MLPClassifier`) · NumPy · SciPy (`ndimage`) · Pillow · joblib · Flask · vanilla HTML/CSS/JS

## Ideas for improvement

- Split touching digits (e.g. using vertical projection profiles)
- Train on EMNIST Digits (500+ writers) for better generalization
- Add a CNN option and compare accuracy
- Support minus signs and decimal points

## Acknowledgements

- [MNIST](http://yann.lecun.com/exdb/mnist/): LeCun, Cortes and Burges
- Otsu's method: N. Otsu, 1979

## License

Add your preferred license here (for example MIT) and include a `LICENSE` file.