import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"

# Load cleaned forex data
df = pd.read_csv(DATA_DIR / "clean_forex_price_data.csv")

df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

# Simple Moving Averages
df["SMA_20"] = df["Close"].rolling(window=20).mean()
df["SMA_50"] = df["Close"].rolling(window=50).mean()

# RSI calculation
delta = df["Close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()

rs = avg_gain / avg_loss
df["RSI_14"] = 100 - (100 / (1 + rs))

# MACD calculation
ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
ema_26 = df["Close"].ewm(span=26, adjust=False).mean()

df["MACD"] = ema_12 - ema_26
df["MACD_Signal"] = df["MACD"].ewm(
    span=9, adjust=False
).mean()

# Generate basic trading signals
df["Signal"] = "HOLD"

buy_condition = (
    (df["SMA_20"] > df["SMA_50"]) &
    (df["MACD"] > df["MACD_Signal"]) &
    (df["RSI_14"] < 70)
)

sell_condition = (
    (df["SMA_20"] < df["SMA_50"]) &
    (df["MACD"] < df["MACD_Signal"]) &
    (df["RSI_14"] > 30)
)

df.loc[buy_condition, "Signal"] = "BUY"
df.loc[sell_condition, "Signal"] = "SELL"

# Save indicator dataset
output_file = DATA_DIR / "forex_technical_indicators.csv"
df.to_csv(output_file, index=False)

print("TECHNICAL INDICATORS COMPLETED")
print("\nLatest indicator values:")
print(df[[
    "DateTime", "Close", "SMA_20",
    "SMA_50", "RSI_14", "MACD", "Signal"
]].tail(10).to_string(index=False))

print("\nSignal counts:")
print(df["Signal"].value_counts())

print("\nSaved:", output_file)