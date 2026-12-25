import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")

# Load saved model package
saved_data = joblib.load(
    MODEL_DIR / "forex_random_forest.pkl"
)

model = saved_data["model"]
threshold = saved_data["threshold"]
features = saved_data["features"]

# Create target
df["Target"] = (
    df["Close"].shift(-1) > df["Close"]
).astype(int)

# Remove missing values
df = df.dropna(subset=features + ["Target"])

X = df[features]
y = df["Target"]

# Chronological 80/20 split
split = int(len(df) * 0.8)

X_test = X.iloc[split:]
y_test = y.iloc[split:]

# Predict using selected threshold
probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

# Evaluation
accuracy = accuracy_score(y_test, predictions)

print("\nUPDATED MODEL EVALUATION")
print("=" * 40)

print("Testing records:", len(X_test))
print("Prediction threshold:", threshold)
print("Accuracy (%):", round(accuracy * 100, 2))

print("\nCLASSIFICATION REPORT")
print("-" * 40)

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["DOWN", "UP"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")
print(cm)

# Plot and save
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["DOWN", "UP"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Updated Forex Model Confusion Matrix")
plt.tight_layout()

graph_path = REPORT_DIR / "confusion_matrix.png"

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nModel evaluation completed successfully.")
print("Graph saved:", graph_path)