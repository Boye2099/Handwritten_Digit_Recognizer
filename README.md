# Real-World Handwritten Digit Reader

A Python-based handwritten digit recognition project that reads
individual digits and multi-digit numbers from photographs, scans, and
screenshots.

The project uses a scikit-learn `MLPClassifier` trained on MNIST, with
shift augmentation to make the model more tolerant of digits that are
not perfectly centred. It then processes an input image, detects
separate digit regions, converts each region into an MNIST-style 28 × 28
image, and predicts the number from left to right.

> **Project status:** Working prototype / academic machine-learning
> project. Recognition quality depends on image quality, handwriting
> style, and successful digit segmentation. Review low-confidence
> predictions rather than treating every result as certain.

## Table of contents

-   [Features](#features)
-   [How it works](#how-it-works)
-   [Project structure](#project-structure)
-   [Requirements](#requirements)
-   [Installation](#installation)
-   [Usage](#usage)
-   [Training data](#training-data)
-   [Model and generated files](#model-and-generated-files)
-   [Configuration](#configuration)
-   [Limitations](#limitations)
-   [Troubleshooting](#troubleshooting)
-   [Future improvements](#future-improvements)
-   [Contributing](#contributing)
-   [License](#license)

## Features

-   Recognises handwritten numerical digits from image files.
-   Supports multi-digit sequences, read from left to right.
-   Uses MNIST through scikit-learn's OpenML interface as its primary
    training dataset.
-   Applies random horizontal and vertical shifts to selected training
    examples.
-   Preprocesses images to reduce noise and compensate for uneven
    lighting.
-   Detects digit regions using connected-component analysis.
-   Normalises detected digits to a centred 28 × 28 representation.
-   Displays detected regions, individual digit predictions, and
    confidence scores.
-   Flags predictions below a configurable confidence threshold.
-   Saves the trained model locally so it can be reused on later runs.
-   Includes a generated-image self-test and a Google Colab upload
    workflow.

## How it works

The application follows this pipeline:

1.  **Load data:** Download MNIST using `fetch_openml`. If the download
    fails, the script falls back to scikit-learn's built-in 8 × 8 digits
    dataset, resized to 28 × 28. The fallback is intended for basic
    testing and is not equivalent to MNIST.
2.  **Prepare training examples:** Scale pixel values to the range 0--1
    and create additional examples by shifting selected images by up to
    three pixels.
3.  **Train or load the classifier:** Train an `MLPClassifier` with
    hidden layers of 256 and 128 units, or load the saved
    `digit_model.joblib` model if it exists.
4.  **Evaluate:** Predict the held-out test set and display accuracy, a
    classification report, and a confusion matrix.
5.  **Preprocess the input image:** Correct image orientation using EXIF
    metadata, convert it to grayscale, resize very large images, reduce
    noise, compensate for uneven lighting, and threshold the result into
    an ink mask.
6.  **Segment digits:** Find connected regions, filter small noise
    regions, merge selected overlapping regions, and order the remaining
    boxes from left to right.
7.  **Normalise each digit:** Crop each region, adjust stroke thickness,
    resize it while preserving its aspect ratio, place it on a 28 × 28
    canvas, and centre it using its centre of mass.
8.  **Predict and report:** Run the classifier on the digit images, join
    the predictions into a number, and print each digit's confidence.
    The visualisation marks predictions below the confidence threshold
    in red.

## Project structure

A simple repository layout is:

``` text
real-world-digit-reader/
├── real_world_digit_reader_v2.py
├── README.md
├── .gitignore
├── requirements.txt
├── digit_model.joblib       # generated after training; normally not committed
└── sample_images/           # optional test images
```

The Python script currently contains the complete workflow in one file.
The `requirements.txt` file should list the dependencies shown below.

## Requirements

-   Python 3.10 or later is recommended.
-   Internet access is needed on the first run to download MNIST from
    OpenML. If the download is unavailable, the script attempts to use
    scikit-learn's built-in digits dataset instead.
-   The following Python packages are required:

``` text
numpy
matplotlib
Pillow
scipy
scikit-learn
joblib
```

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Replace the repository URL with your own GitHub repository address.

### 2. Create a virtual environment

**Windows PowerShell**

``` powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python
executable directly:

``` powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the repository includes `requirements.txt`:

``` bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Otherwise, install the packages directly:

``` bash
python -m pip install numpy matplotlib Pillow scipy scikit-learn joblib
```

## Usage

### Run with an image from your computer

Place an image in the project directory or provide its full path:

``` bash
python real_world_digit_reader_v2.py sample_images/handwritten_number.jpg
```

Supported image extensions are:

-   `.png`
-   `.jpg`
-   `.jpeg`
-   `.bmp`
-   `.webp`

You can also provide more than one image path:

``` bash
python real_world_digit_reader_v2.py image_one.png image_two.jpg
```

On the first run, the program downloads the training data when possible,
trains the model, and saves it as `digit_model.joblib`. Later runs load
that saved model.

### Run without an image argument

``` bash
python real_world_digit_reader_v2.py
```

The script runs its built-in synthetic-image demonstration. It also
prints evaluation metrics for the selected training-data source.

### Run in Google Colab

The script includes a Colab upload helper. Upload the Python file to a
Colab notebook and run it:

``` python
%run real_world_digit_reader_v2.py
```

When the script detects the Colab environment and no local image
argument is supplied, it opens the file-upload flow. You can also paste
the script's `# %%` sections into separate notebook cells, following
their order.

## Training data

### Primary dataset: MNIST

The script requests the `mnist_784` dataset from OpenML through
`sklearn.datasets.fetch_openml`.

-   Total images: 70,000
-   Image dimensions: 28 × 28 pixels
-   Training split used by the script: first 60,000 examples
-   Held-out evaluation split: final 10,000 examples
-   Pixel values are converted to floating-point values between 0 and 1.

The dataset is downloaded at runtime; it is not bundled with this
repository.

### Fallback dataset: scikit-learn digits

If MNIST cannot be downloaded, the script uses
`sklearn.datasets.load_digits`, which contains much smaller 8 × 8
images. These images are resized and padded to 28 × 28 before training.

**Important:** The fallback dataset is substantially different from
MNIST and contains far fewer examples. Results from fallback training
should not be presented as MNIST test performance, and real-world
handwriting recognition may be poor.

## Model and generated files

The classifier is a scikit-learn `MLPClassifier` configured with:

-   Hidden layer sizes: `(256, 128)`
-   Early stopping: enabled
-   Maximum iterations: `40`
-   Random state: `42`

The model is saved locally to:

``` text
digit_model.joblib
```

This file is generated automatically after training. It is excluded from
version control by the supplied `.gitignore`, because it can be
recreated by running the program. If you choose to distribute a
pre-trained model, document its training data and version separately.

Only load Joblib model files from sources you trust. Deserialising
untrusted Joblib/pickle files can execute unsafe code.

## Configuration

The main settings are defined near the top of the Python file:

  ------------------------------------------------------------------------
  Setting                                    Default Purpose
  --------------------- ---------------------------- ---------------------
  `MODEL_PATH`                  `digit_model.joblib` Location used to save
                                                     and load the trained
                                                     classifier.

  `LOW_CONF`                                  `0.70` Predictions below
                                                     this confidence are
                                                     highlighted for
                                                     review.

  Augmentation count                         `30000` Maximum number of
                                                     shifted training
                                                     examples added.

  Maximum shift                           `3` pixels Maximum horizontal or
                                                     vertical shift used
                                                     for augmentation.
  ------------------------------------------------------------------------

The confidence value is the classifier's predicted class probability. It
is a useful warning signal, but it is not a guarantee that a prediction
is correct or a calibrated measure of real-world certainty.

## Limitations

-   **Touching digits:** The segmentation method can treat physically
    connected digits as one region. This can cause multi-digit numbers
    to be read incorrectly.
-   **Image quality:** Blurry, low-resolution, poorly lit, or heavily
    shadowed images can reduce recognition quality.
-   **Handwriting variation:** The model is trained on MNIST-style
    digits and may perform differently on handwriting that differs
    substantially from the training data.
-   **Non-digit marks:** Lines, boxes, punctuation, ruled paper, and
    other marks may interfere with segmentation.
-   **Number layout:** The current implementation expects digits
    arranged approximately in one horizontal line and reads detected
    regions from left to right.
-   **Fallback performance:** The small scikit-learn digits dataset is
    only a fallback for testing and should not be treated as a
    substitute for MNIST.
-   **Evaluation scope:** The displayed test metrics measure performance
    on the selected dataset's held-out split. They do not establish
    accuracy on arbitrary photographs or every handwriting style.

For best results, use a clear image with good lighting, dark writing on
plain paper, and visible gaps between digits.

## Troubleshooting

### MNIST cannot be downloaded

Check your internet connection and try again. The script will attempt to
use the built-in digits fallback if the download fails. Remember that
fallback results are not directly comparable to MNIST results.

### The program keeps training

The script reuses `digit_model.joblib` when that file exists in the
current working directory. Make sure you run the program from the
directory containing the saved model. If you intentionally want to train
again, remove the generated model file and rerun the script.

### No digits are detected

Try a sharper, brighter image with dark writing on plain paper. Keep the
full number in the frame and avoid shadows or distracting marks.

### Two digits are read as one

Leave a visible gap between handwritten digits. The current
connected-component segmentation has a known limitation with physically
touching digits.

### A prediction is highlighted in red

The predicted probability is below the configured `LOW_CONF` threshold.
Inspect that digit in the displayed normalised image and verify the
result manually.

### A package is missing

Activate the project's virtual environment and install the dependencies:

``` bash
python -m pip install -r requirements.txt
```

## Future improvements

Potential next steps include:

-   Add a dedicated test suite for preprocessing, segmentation, and
    prediction.
-   Separate data loading, model training, image processing, and
    command-line handling into modules.
-   Add support for more robust segmentation of touching digits.
-   Evaluate on a separate collection of real handwritten photographs.
-   Record per-image predictions and evaluation results for repeatable
    experiments.
-   Add command-line options for model paths, confidence thresholds, and
    visualisation.
-   Calibrate confidence scores and report precision, recall, and
    per-digit error analysis.
-   Package the application for easier installation and use.

These are proposed improvements, not features currently implemented.

## Contributing

Contributions and suggestions are welcome.

1.  Fork the repository.
2.  Create a feature branch.
3.  Make a focused change.
4.  Test the change with representative images.
5.  Open a pull request describing the change and its test results.

Please do not commit virtual environments, local secrets, cache files,
or generated model files unless there is a clear reason to include them.

## License

No license has been selected for this project yet. Unless a license is
added to the repository, the default copyright rules apply and others do
not automatically receive permission to reuse, modify, or distribute the
code.

Before public submission, choose a license if you intend to permit
reuse, and add the corresponding `LICENSE` file. For example, the MIT
License is a common permissive option, but select a license that matches
your intentions.
