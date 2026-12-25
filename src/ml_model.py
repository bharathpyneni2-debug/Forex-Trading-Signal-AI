import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")

# Create next-period direction target
df["Target"] = (
    df["Close"].shift(-1) > df["Close"]
).astype(int)

# Features
features = [
    "Open", "High", "Low", "Close",
    "Volume", "Spread", "SMA_20",
    "SMA_50", "RSI_14", "MACD",
    "MACD_Signal"
]

# Remove missing values
df = df.dropna(subset=features + ["Target"])

X = df[features]
y = df["Target"]

# Chronological 80/20 split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("\nFOREX MODEL IMPROVEMENT")
print("=" * 45)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

# Candidate class weights
class_weights = [
    "balanced",
    {0: 1, 1: 1.5},
    {0: 1, 1: 2},
    {0: 1, 1: 3}
]

best_model = None
best_threshold = None
best_score = -1
best_results = None

# Test different models and thresholds
for weight in class_weights:

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        class_weight=weight
    )

    model.fit(X_train, y_train)

    # UP probability
    probabilities = model.predict_proba(X_test)[:, 1]

    for threshold in [0.30, 0.35, 0.40, 0.45, 0.50]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        up_precision = precision_score(
            y_test, predictions,
            pos_label=1, zero_division=0
        )

        up_recall = recall_score(
            y_test, predictions,
            pos_label=1, zero_division=0
        )

        up_f1 = f1_score(
            y_test, predictions,
            pos_label=1, zero_division=0
        )

        accuracy = accuracy_score(
            y_test, predictions
        )

        print(
            f"\nWeight: {weight} | "
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {accuracy:.3f} | "
            f"UP Precision: {up_precision:.3f} | "
            f"UP Recall: {up_recall:.3f} | "
            f"UP F1: {up_f1:.3f}"
        )

        # Select model using UP F1-score
        if up_f1 > best_score:
            best_score = up_f1
            best_model = model
            best_threshold = threshold
            best_results = predictions.copy()

# Final evaluation
print("\nBEST MODEL RESULTS")
print("=" * 45)

print("Best threshold:", best_threshold)
print("Best UP F1-score:", round(best_score, 4))

print("\nAccuracy (%):",
      round(accuracy_score(y_test, best_results) * 100, 2))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        best_results,
        labels=[0, 1],
        target_names=["DOWN", "UP"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        best_results,
        labels=[0, 1]
    )
)

# Save model and selected threshold
joblib.dump(
    {
        "model": best_model,
        "threshold": best_threshold,
        "features": features
    },
    MODEL_DIR / "forex_random_forest.pkl"
)

print("\nImproved model saved successfully.")
print("Model training completed.")