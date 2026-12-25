import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")

# Create next-period target
df["Target"] = (
    df["Close"].shift(-1) > df["Close"]
).astype(int)

features = [
    "Open", "High", "Low", "Close",
    "Volume", "Spread", "SMA_20",
    "SMA_50", "RSI_14", "MACD",
    "MACD_Signal"
]

df = df.dropna(subset=features + ["Target"]).reset_index(drop=True)

X = df[features]
y = df["Target"]

# Chronological 60/20/20 split
n = len(df)
train_end = int(n * 0.60)
val_end = int(n * 0.80)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:val_end]
y_test = y.iloc[val_end:]

print("\nLEAKAGE-FREE MODEL EVALUATION")
print("=" * 45)
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# Train candidate models
candidates = []

for weight in ["balanced", None]:
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=8,
        class_weight=weight,
        random_state=42
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in [0.40, 0.45, 0.50, 0.55, 0.60]:
        predictions = (probabilities >= threshold).astype(int)

        up_f1 = f1_score(
            y_val, predictions,
            pos_label=1,
            zero_division=0
        )

        candidates.append({
            "model": model,
            "threshold": threshold,
            "validation_f1": up_f1,
            "weight": weight
        })

        print(
            f"Weight={weight}, Threshold={threshold:.2f}, "
            f"Validation UP F1={up_f1:.4f}"
        )

# Select using validation data only
best = max(candidates, key=lambda item: item["validation_f1"])

best_model = best["model"]
best_threshold = best["threshold"]

# Evaluate once on untouched test data
test_probabilities = best_model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("=" * 45)
print("Selected weight:", best["weight"])
print("Selected threshold:", best_threshold)
print("Validation UP F1:", round(best["validation_f1"], 4))
print("Test accuracy (%):", round(
    accuracy_score(y_test, test_predictions) * 100, 2
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["DOWN", "UP"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

# Save model
joblib.dump(
    {
        "model": best_model,
        "threshold": best_threshold,
        "features": features
    },
    MODEL_DIR / "forex_random_forest.pkl"
)

print("\nModel saved successfully.")