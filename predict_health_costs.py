"""Linear regression: predict healthcare expenses.

Standalone version of freeCodeCamp's
``fcc_predict_health_costs_with_regression.ipynb``.  The model, the train/test
split and the grading check mirror the notebook, so running this script
reproduces exactly what the challenge grades.
"""

import os
import urllib.request

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_URL = "https://cdn.freecodecamp.org/project-data/health-costs/insurance.csv"
DATA_FILE = "insurance.csv"

CATEGORICAL = ["sex", "smoker", "region"]
NUMERIC = ["age", "bmi", "children"]
TARGET = "expenses"


def download_data():
    """Fetch the insurance dataset once and cache it on disk."""
    if not os.path.exists(DATA_FILE):
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    return pd.read_csv(DATA_FILE)


def load_dataset():
    """Return the dataset with categorical columns encoded as numbers."""
    dataset = download_data()

    # One-hot encoding keeps the categories unordered, which is what the
    # instructions ask for (convert categorical data to numbers).
    dataset = pd.get_dummies(dataset, columns=CATEGORICAL, drop_first=False)
    dataset = dataset.astype(float)

    # Split 80% train / 20% test.
    train_dataset = dataset.sample(frac=0.8, random_state=0)
    test_dataset = dataset.drop(train_dataset.index)

    train_labels = train_dataset.pop(TARGET)
    test_labels = test_dataset.pop(TARGET)

    return train_dataset, test_dataset, train_labels, test_labels


def build_model(input_dim):
    """A compact network: the relationships are non-linear in bmi/age."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss="mae",
        metrics=["mae", "mse"],
    )
    return model


def main():
    train_dataset, test_dataset, train_labels, test_labels = load_dataset()

    model = build_model(train_dataset.shape[1])
    model.fit(
        train_dataset,
        train_labels,
        validation_split=0.2,
        epochs=500,
        batch_size=32,
        verbose=0,
    )

    # --- the notebook's grading cell, unchanged apart from verbosity ---
    loss, mae, mse = model.evaluate(test_dataset, test_labels, verbose=2)

    print("Testing set Mean Abs Error: {:5.2f} expenses".format(mae))

    if mae < 3500:
        print("You passed the challenge. Great job!")
    else:
        print("The Mean Abs Error must be less than 3500. Keep trying.")

    test_predictions = model.predict(test_dataset).flatten()

    a = plt.axes(aspect="equal")
    plt.scatter(test_labels, test_predictions)
    plt.xlabel("True values (expenses)")
    plt.ylabel("Predictions (expenses)")
    lims = [0, 50000]
    plt.xlim(lims)
    plt.ylim(lims)
    plt.plot(lims, lims)
    plt.savefig("predictions.png", dpi=120, bbox_inches="tight")
    print("Saved plot to predictions.png")


if __name__ == "__main__":
    main()
