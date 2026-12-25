import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load datasets
forex = pd.read_csv(DATA_DIR / "forex_price_data.csv")
mc = pd.read_csv(DATA_DIR / "mc_scenarios.csv")
trades = pd.read_csv(DATA_DIR / "trade_log.csv")

# Convert date columns
forex["DateTime"] = pd.to_datetime(forex["DateTime"])
trades["EntryDateTime"] = pd.to_datetime(trades["EntryDateTime"])
trades["ExitDateTime"] = pd.to_datetime(
    trades["ExitDateTime"], errors="coerce"
)

# Check duplicates
print("Forex duplicates:", forex.duplicated().sum())
print("MC duplicates:", mc.duplicated().sum())
print("Trade duplicates:", trades.duplicated().sum())

# Check invalid price records
invalid_prices = (
    (forex["High"] < forex["Low"]) |
    (forex["Open"] <= 0) |
    (forex["Close"] <= 0) |
    (forex["Low"] <= 0)
)

print("Invalid forex price rows:", invalid_prices.sum())

# Save cleaned datasets
forex.to_csv(OUTPUT_DIR / "clean_forex_price_data.csv", index=False)
mc.to_csv(OUTPUT_DIR / "clean_mc_scenarios.csv", index=False)
trades.to_csv(OUTPUT_DIR / "clean_trade_log.csv", index=False)

print("\nData cleaning completed.")
print("Cleaned files saved in outputs folder.")