# Real-World Handwritten Digit Reader

A handwritten digit reader that works on real photos, not just clean test images. Give it a photo, a scan, or a drawing of a single digit or a whole number. It cleans the image, finds each digit, and tells you what number it sees. It also shows how confident it is in each digit and marks the shaky ones in red.



## How it works

photo -> clean ink -> find each digit -> MNIST-style 28x28 -> neural network -> number

1. **Preprocessing:** removes shadows and uneven lighting, then separates ink from paper using Otsu thresholding. It works for dark ink on paper and chalk on a blackboard.
2. **Segmentation:** finds one box around each digit and sorts them left to right.
3. **Normalization:** fixes stroke thickness, fits each digit into 20x20, and centers it in a 28x28 image by center of mass, the same way MNIST was made.
4. **Prediction:** a neural network predicts each digit and gives a confidence score. Digits below 70% confidence are marked red.

## Model

- scikit-learn `MLPClassifier` with two hidden layers (256 and 128 neurons)
- Trained on the MNIST dataset (60,000 training and 10,000 test images)
- 30,000 extra shifted images added during training, so the model handles off-center digits
- Test accuracy on MNIST: [WRITE YOUR ACCURACY, e.g. 98.0%]

## Dataset

MNIST handwritten digits: https://www.openml.org/d/554

## Project files

| File | Purpose |
|------|---------|
| `app.py` | Flask web app (upload and draw pages) |
| `digit_reader.py` | The image pipeline and prediction |
| `train.py` | Trains the model and saves `digit_model.joblib` |
| `digit_model.joblib` | The trained model |
| `real_world_digit_reader_v2.py` | Original Colab/script version |
| `requirements.txt` | Python libraries |
| `render.yaml` | Render deployment settings |

## Run it locally

```
pip install -r requirements.txt
python train.py
python app.py
```

Then open http://localhost:5000 in your browser.

## Deploy on Render

1. Train the model with `python train.py` (use Colab if your computer is slow).
2. Upload all files, including `digit_model.joblib`, to this repo.
3. On Render, choose **New > Web Service** and connect this repo.
4. Use build command `pip install -r requirements.txt` and start command `gunicorn app:app --workers 1 --timeout 120`.
5. Choose the Free plan and deploy.

The free plan sleeps after inactivity, so the first visit may take about a minute.

## Tips for best results

- Use dark pen on plain paper.
- Take the photo in good light.
- Leave a small gap between digits.

## Known limitations

- Digits that touch each other are read as one digit.
- The model is a simple neural network, so a CNN would likely be more accurate.
- Very messy handwriting gets a low confidence score.

## Problems we solved

- **Off-center digits:** added shifted training images.
- **Shadows and bad lighting:** estimated the paper background and removed it.
- **Different pen thickness:** adjusted stroke width to match MNIST.
- **Multi-digit numbers:** found each digit separately and read them left to right.

