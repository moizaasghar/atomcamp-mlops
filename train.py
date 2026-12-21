"""Train the sentiment model with the settings in params.yaml.

Run:  python train.py
"""

import json
import os

import joblib
import trackio
import yaml
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline


def load_data(params):
    """The data named in the settings: an exact version of the dataset, and how much of it to use."""
    # The dataset comes with a fixed train / validation / test split
    data = load_dataset(params["dataset"], revision=params["data_version"])
    # Use train_fraction of the training reviews. The fixed seed picks the same reviews every time.
    count = round(len(data["train"]) * params["train_fraction"])
    data["train"] = data["train"].shuffle(seed=42).select(range(count))
    return data


def train(params, data):
    """Train a model on this data with these settings. Returns the model and its results."""
    train_set = data["train"].to_pandas()
    val_set = data["validation"].to_pandas()
    test_set = data["test"].to_pandas()

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),  # turns each review into numbers
        LogisticRegression(alpha=1 / params["C"], max_iter=1000),  # scikit-learn 1.10+ calls 1/C "alpha"
    )
    model.fit(train_set["text"], train_set["label"])

    # Validation accuracy is for choosing settings; test accuracy is the final, honest score.
    metrics = {
        "train_reviews": len(train_set),
        "val_accuracy": round(float(accuracy_score(val_set["label"], model.predict(val_set["text"]))), 4),
        "test_accuracy": round(float(accuracy_score(test_set["label"], model.predict(test_set["text"]))), 4),
    }
    return model, metrics


def record_in_trackio(params, metrics):
    """Record one run (its settings and results) in Trackio, so every experiment is kept."""
    trackio.init(project="atomcamp-mlops-sweep", name=f"C={params['C']}", config=params)
    trackio.log(metrics)
    trackio.finish()


def save(model, params, metrics):
    """Save the model together with the settings and the results that belong to it."""
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/model.joblib")
    with open("model/params.yaml", "w") as f:
        yaml.safe_dump(params, f, sort_keys=False)
    with open("model/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    data = load_data(params)
    model, metrics = train(params, data)
    print("Settings:", params)
    print("Result:  ", metrics)

    record_in_trackio(params, metrics)
    save(model, params, metrics)
    print("Saved to the model/ folder")
