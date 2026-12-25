import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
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

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=features + ["Target"])

X = df[features]
y = df["Target"]

# Chronological 60/20/20 split
n = len(df)

train_end = int(n * 0.60)
validation_end = int(n * 0.80)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:validation_end]
y_val = y.iloc[train_end:validation_end]

X_test = X.iloc[validation_end:]
y_test = y.iloc[validation_end:]

print("\nMODEL COMPARISON")
print("=" * 45)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# Models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}

results = []
trained_models = {}

# Train and evaluate on validation data
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "UP_Precision": precision,
        "UP_Recall": recall,
        "UP_F1": f1
    })

    trained_models[name] = model

# Display comparison
results_df = pd.DataFrame(results)

print("\nVALIDATION RESULTS")
print("-" * 45)
print(results_df.to_string(index=False))

# Select model by validation UP F1-score
best_name = results_df.sort_values(
    by="UP_F1",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_name]

print("\nBEST VALIDATION MODEL:", best_name)

# Evaluate selected model once on final test data
test_predictions = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("-" * 45)

print(
    "Accuracy (%):",
    round(accuracy_score(y_test, test_predictions) * 100, 2)
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["DOWN", "UP"],
    zero_division=0
))

# Save validation comparison
results_path = REPORT_DIR / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\nComparison saved:", results_path)
print("Model comparison completed.")