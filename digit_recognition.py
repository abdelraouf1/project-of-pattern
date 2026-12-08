"""Handwritten Digit Recognition using Pattern Recognition Techniques.

Run:            python digit_recognition.py
Test own image: python digit_recognition.py --image my_digit.png
"""
import argparse
import gzip
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, precision_score, recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

TRAIN_SIZE = 20000      # set to 60000 for higher accuracy (much slower)
PCA_COMPONENTS = 50
DATA_DIR = Path("data")
OUT_DIR = Path("results")
URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"


# ---------- 1. Dataset collection ----------
def load_idx(name, offset):
    path = DATA_DIR / name
    if not path.exists():
        print("Downloading", name)
        urllib.request.urlretrieve(URL + name, path)
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load_mnist():
    DATA_DIR.mkdir(exist_ok=True)
    x_train = load_idx("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y_train = load_idx("train-labels-idx1-ubyte.gz", 8)
    x_test = load_idx("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y_test = load_idx("t10k-labels-idx1-ubyte.gz", 8)
    return x_train, y_train, x_test, y_test


# ---------- 2. Preprocessing ----------
def preprocess(images):
    """Scale to [0, 1] and flatten each 28x28 image to 784 values."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def prepare_own_image(path):
    """Resize any digit photo to the MNIST format (white digit on black, 28x28)."""
    img = np.array(Image.open(path).convert("L"), dtype=np.float32)
    if img.mean() > 127:                 # dark ink on light paper: invert
        img = 255 - img
    img[img < 80] = 0                    # remove background noise
    ys, xs = np.nonzero(img)
    if len(ys) == 0:
        raise ValueError("No digit found in the image")
    digit = Image.fromarray(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8))
    scale = 20 / max(digit.size)         # longest side becomes 20 pixels
    digit = digit.resize((max(1, round(digit.width * scale)),
                          max(1, round(digit.height * scale))))
    canvas = Image.new("L", (28, 28), 0)
    d = np.array(digit, dtype=np.float32)
    rows, cols = np.indices(d.shape)     # center by mass, as MNIST does
    cy, cx = (rows * d).sum() / d.sum(), (cols * d).sum() / d.sum()
    left = int(np.clip(round(13.5 - cx), 0, 28 - digit.width))
    top = int(np.clip(round(13.5 - cy), 0, 28 - digit.height))
    canvas.paste(digit, (left, top))
    return np.array(canvas)[None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="path to your own handwritten digit")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    x_train_img, y_train, x_test_img, y_test = load_mnist()
    x_train_img, y_train = x_train_img[:TRAIN_SIZE], y_train[:TRAIN_SIZE]
    x_train, x_test = preprocess(x_train_img), preprocess(x_test_img)

    # ---------- 3. Feature extraction ----------
    pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
    features = {
        "Pixels": (x_train, x_test),
        "PCA": (pca.fit_transform(x_train), pca.transform(x_test)),
    }
    print(f"PCA keeps {pca.explained_variance_ratio_.sum():.1%} of the variance")

    # ---------- 4. Classification  +  5. Evaluation ----------
    rows, models = [], {}
    for feat_name, (tr, te) in features.items():
        for name, model in [("KNN", KNeighborsClassifier(n_neighbors=3)),
                            ("SVM", SVC(kernel="rbf", C=10, gamma="scale")),
                            ("Naive Bayes", GaussianNB())]:
            start = time.time()
            model.fit(tr, y_train)
            pred = model.predict(te)
            label = f"{name} ({feat_name})"
            rows.append({
                "Model": name, "Features": feat_name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, average="macro"),
                "Recall": recall_score(y_test, pred, average="macro"),
                "Time (s)": round(time.time() - start, 1),
            })
            models[(name, feat_name)] = model
            print(f"\n=== {label} ===")
            print(classification_report(y_test, pred, digits=4))
            ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
            plt.title(label)
            plt.savefig(OUT_DIR / f"cm_{name.replace(' ', '_')}_{feat_name}.png", dpi=150)
            plt.close()

    table = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    print("\n" + table.to_string(index=False, float_format="%.4f"))

    table.pivot(index="Model", columns="Features", values="Accuracy").plot.bar(rot=0)
    plt.ylim(0.4, 1.0)
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "accuracy.png", dpi=150)
    plt.close()

    if args.image:
        sample = pca.transform(preprocess(prepare_own_image(args.image)))
        print("\nPredicted digit:", models[("SVM", "PCA")].predict(sample)[0])


if __name__ == "__main__":
    main()
