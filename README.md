# Real-World Handwritten Digit Reader

Reads handwritten digits and multi-digit numbers from a photo or a drawing.
Pipeline: photo -> clean ink -> find each digit -> MNIST-style 28x28 -> neural network -> number.

Model: scikit-learn MLPClassifier (256-128), trained on MNIST with shift augmentation.

## Files
- `app.py` - Flask web app
- `digit_reader.py` - the image pipeline and prediction
- `train.py` - trains the model and saves `digit_model.joblib`
- `digit_model.joblib` - the trained model (commit this to the repo)
- `requirements.txt`, `render.yaml` - deployment

## Run locally
    pip install -r requirements.txt
    python train.py
    python app.py

## Known limitation
Digits that touch each other are read as one digit.
