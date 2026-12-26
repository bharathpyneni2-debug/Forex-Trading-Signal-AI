import pandas as pd
from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# --------------------------------
# PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "forex_technical_indicators.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------
# LOAD DATA
# --------------------------------

df = pd.read_csv(DATA_PATH)

df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

# Remove final row because next-period price is unavailable
df = df.iloc[:-1].copy()

features = [
    "Open", "High", "Low", "Close",
    "Volume", "Spread", "SMA_20", "SMA_50",
    "RSI_14", "MACD", "MACD_Signal"
]

X = df[features]
y = df["Target"]


# --------------------------------
# CHRONOLOGICAL DATA SPLIT
# --------------------------------

n = len(df)

train_end = int(n * 0.60)
test_start = int(n * 0.80)

X_train = X.iloc[:train_end].copy()
y_train = y.iloc[:train_end].copy()

X_test = X.iloc[test_start:].copy()
y_test = y.iloc[test_start:].copy()


# --------------------------------
# HANDLE MISSING VALUES
# --------------------------------

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=features,
    index=X_train.index
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=features,
    index=X_test.index
)

print("\nDATA VALIDATION")
print("=" * 50)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Missing training values:", X_train.isna().sum().sum())
print("Missing testing values:", X_test.isna().sum().sum())


# --------------------------------
# DEFINE MODELS
# --------------------------------

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=8,
        random_state=42,
        class_weight="balanced"
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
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
}


# --------------------------------
# TRAIN AND EVALUATE
# --------------------------------

results = []

print("\nMODEL TRAINING")
print("=" * 50)

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision_UP": round(precision * 100, 2),
        "Recall_UP": round(recall * 100, 2),
        "F1_UP": round(f1 * 100, 2)
    })

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("UP Precision:", round(precision * 100, 2), "%")
    print("UP Recall:", round(recall * 100, 2), "%")
    print("UP F1:", round(f1 * 100, 2), "%")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))


# --------------------------------
# MODEL COMPARISON
# --------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_UP",
    ascending=False
)

print("\n\nALL MODELS COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# --------------------------------
# SAVE RESULTS
# --------------------------------

output_path = REPORT_DIR / "all_models_comparison.csv"

results_df.to_csv(output_path, index=False)

print("\nComparison saved successfully:")
print(output_path)

print("\nMODEL COMPARISON COMPLETED")