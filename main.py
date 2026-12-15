"""sklearn-classifier — train your first ML model in 5 lines.

Demo: classify synthetic messages as spam / not-spam from simple numeric
features with scikit-learn's DecisionTreeClassifier. The data is generated
locally with a fixed seed (make_classification) — no downloads, no personal
data, no API keys.

Honest limit: the features are synthetic numbers, not real messages. The
scikit-learn API used here (fit / predict / accuracy_score) is exactly the
same one you would use on real data.

Run:
    python main.py --demo     # train on synthetic data, print accuracy + a sample prediction
"""

import argparse

from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

LABELS = {0: "not spam", 1: "spam"}


def make_data(n_samples=200, random_state=42):
    """Synthetic 4-feature, 2-class dataset (deterministic for a given seed)."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        random_state=random_state,
    )
    return X, y


def train_model(X_train, y_train):
    """The 5-line model: create, fit, done."""
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Accuracy on held-out data the model never saw."""
    return accuracy_score(y_test, model.predict(X_test))


def predict_label(model, features):
    """Predict one sample and return a human label."""
    return LABELS[int(model.predict([features])[0])]


def demo():
    X, y = make_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    model = train_model(X_train, y_train)
    acc = evaluate(model, X_test, y_test)
    print(f"Accuracy: {acc:.0%}")
    print(f"Sample message -> {predict_label(model, X_test[0])}")
    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a first scikit-learn classifier.")
    parser.add_argument("--demo", action="store_true", help="train and print accuracy")
    args = parser.parse_args()
    demo()
