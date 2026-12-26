import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "forex_technical_indicators.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

# Create next-period direction target
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
df = df.iloc[:-1].copy()

features = [
    "Open", "High", "Low", "Close",
    "Volume", "Spread", "SMA_20", "SMA_50",
    "RSI_14", "MACD", "MACD_Signal"
]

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

# Train XGBoost
model = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

model.fit(X_train, y_train)

# Validation and test predictions
val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

print("\nXGBOOST MODEL RESULTS")
print("=" * 45)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nValidation accuracy:",
      round(accuracy_score(y_val, val_predictions) * 100, 2), "%")

print("\nTest accuracy:",
      round(accuracy_score(y_test, test_predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["DOWN", "UP"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_predictions))

# Save model
joblib.dump(
    {"model": model, "features": features},
    MODEL_DIR / "forex_xgboost.pkl"
)

print("\nXGBoost model saved successfully.")