# Real-World Handwritten Digit Reader

Reads handwritten digits and whole numbers from a photo or a drawing.
Pipeline: photo -> clean ink -> find each digit -> MNIST-style 28x28 -> neural network -> number.
Digits the model is unsure about are marked in red.

**Live demo:** https://digit-reader-fume.onrender.com

## Model
- Neural network with two hidden layers (256 and 128 neurons), trained with scikit-learn on MNIST
- 30,000 extra shifted images added during training for off-center digits
- Weights are saved in `digit_model.npz`, so the web app only needs numpy


## Files
| File | Purpose |
|------|---------|
| `app.py` | Flask web app (upload and draw pages) |
| `digit_reader.py` | Image pipeline and prediction |
| `train.py` | Trains on your local MNIST files, saves `digit_model.npz` |
| `digit_model.npz` | The trained model |
| `requirements.txt` | Libraries for the web app (Render) |
| `requirements-train.txt` | Libraries for training |
| `render.yaml` | Render settings |

## Train (on your own computer)
1. Put your MNIST files in the project folder or in a subfolder called `mnist`.
   Any one of these works: `mnist_train.csv` + `mnist_test.csv`, the four `*-ubyte` files, or `mnist.npz`.
2. Run:
```
pip install -r requirements-train.txt
python train.py
```
3. This creates `digit_model.npz`.

## Run locally
```
pip install -r requirements.txt
python app.py
```
Open http://localhost:5000

## Deploy on Render
1. Upload all files, including `digit_model.npz`, to GitHub. Do not upload the MNIST dataset (it is too large).
2. On Render choose New > Web Service and connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app --workers 1 --timeout 120`
5. Choose the Free plan. Open `/health` on your link to check that `model_loaded` is true.

## Known limitations
- Digits that touch are read as one digit.
- A CNN would likely be more accurate than this simple network.

