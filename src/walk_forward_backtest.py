import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score


# -----------------------------------
# PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "forex_technical_indicators.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv(DATA_PATH)

df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

# Predict whether the next closing price increases
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

# Remove final row (no next-period price)
df = df.iloc[:-1].copy()


# -----------------------------------
# FEATURES
# -----------------------------------

features = [
    "Open", "High", "Low", "Close",
    "Volume", "Spread", "SMA_20",
    "SMA_50", "RSI_14", "MACD",
    "MACD_Signal"
]


# -----------------------------------
# WALK-FORWARD SETTINGS
# -----------------------------------

INITIAL_TRAIN_SIZE = 250
TEST_WINDOW_SIZE = 50

results = []

print("\nWALK-FORWARD BACKTEST")
print("=" * 55)


# -----------------------------------
# WALK-FORWARD PROCESS
# -----------------------------------

fold = 1
start = INITIAL_TRAIN_SIZE

while start < len(df):

    end = min(start + TEST_WINDOW_SIZE, len(df))

    train_data = df.iloc[:start]
    test_data = df.iloc[start:end]

    X_train = train_data[features]
    y_train = train_data["Target"]

    X_test = test_data[features]
    y_test = test_data["Target"]

    # Impute missing values using training data only
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # Train model
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    fold_results = {
        "Fold": fold,
        "Train_Records": len(train_data),
        "Test_Records": len(test_data),
        "Test_Start": test_data["DateTime"].iloc[0],
        "Test_End": test_data["DateTime"].iloc[-1],
        "Accuracy": accuracy * 100,
        "UP_F1": f1 * 100
    }

    results.append(fold_results)

    print(
        f"Fold {fold}: "
        f"Train={len(train_data)}, "
        f"Test={len(test_data)}, "
        f"Accuracy={accuracy * 100:.2f}%"
    )

    fold += 1
    start = end


# -----------------------------------
# SAVE RESULTS
# -----------------------------------

results_df = pd.DataFrame(results)

results_path = OUTPUT_DIR / "walk_forward_results.csv"
results_df.to_csv(results_path, index=False)


# -----------------------------------
# SUMMARY
# -----------------------------------

print("\nWALK-FORWARD SUMMARY")
print("=" * 55)

print("Total folds:", len(results_df))
print("Average accuracy:",
      round(results_df["Accuracy"].mean(), 2), "%")

print("Average UP F1:",
      round(results_df["UP_F1"].mean(), 2), "%")

print("\nResults saved:", results_path)


# -----------------------------------
# ACCURACY CHART
# -----------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Fold"],
    results_df["Accuracy"],
    marker="o",
    label="Accuracy"
)

plt.axhline(
    results_df["Accuracy"].mean(),
    linestyle="--",
    label="Average Accuracy"
)

plt.title("Forex Walk-Forward Accuracy")
plt.xlabel("Walk-Forward Fold")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "walk_forward_accuracy.png",
    dpi=300
)

plt.close()

print("Walk-forward chart saved successfully.")
print("\nWALK-FORWARD BACKTEST COMPLETED")