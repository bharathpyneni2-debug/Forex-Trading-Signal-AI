import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

df = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")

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

n = len(df)
val_end = int(n * 0.80)

y_test = df["Target"].iloc[val_end:]

strategies = {
    "Always DOWN": [0] * len(y_test),
    "Always UP": [1] * len(y_test)
}

print("\nBASELINE COMPARISON")
print("=" * 45)

for name, predictions in strategies.items():
    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print("Accuracy (%):", round(accuracy * 100, 2))
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["DOWN", "UP"],
        zero_division=0
    ))

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\nBaseline comparison completed.")