import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("outputs/forex_technical_indicators.csv")
df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

# 2. Create next-period prediction target
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
df = df.iloc[:-1].copy()

# 3. Select features
features = [
    "Open", "High", "Low", "Close", "Volume", "Spread",
    "SMA_20", "SMA_50", "RSI_14", "MACD", "MACD_Signal"
]

X = df[features]
y = df["Target"]

# 4. Chronological train-test split
split = int(len(df) * 0.80)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 5. Random Forest pipeline
rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=8,
        random_state=42
    ))
])

# 6. XGBoost pipeline
xgb_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    ))
])

# 7. Train both models
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

# 8. Combine probabilities (soft voting)
rf_prob = rf_model.predict_proba(X_test)[:, 1]
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

ensemble_prob = (rf_prob + xgb_prob) / 2
ensemble_pred = (ensemble_prob >= 0.50).astype(int)

# 9. Evaluate ensemble
accuracy = accuracy_score(y_test, ensemble_pred)
precision = precision_score(y_test, ensemble_pred, zero_division=0)
recall = recall_score(y_test, ensemble_pred, zero_division=0)
f1 = f1_score(y_test, ensemble_pred, zero_division=0)

print("\nRANDOM FOREST + XGBOOST ENSEMBLE")
print("=" * 45)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, ensemble_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test, ensemble_pred,
    target_names=["DOWN", "UP"],
    zero_division=0
))

# 10. Save results
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

joblib.dump({
    "random_forest": rf_model,
    "xgboost": xgb_model,
    "features": features,
    "threshold": 0.50
}, "models/forex_ensemble.pkl")

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": ensemble_pred,
    "Probability_UP": ensemble_prob
})

results.to_csv("outputs/ensemble_predictions.csv", index=False)

print("\nEnsemble model saved successfully.")
print("Predictions saved successfully.")