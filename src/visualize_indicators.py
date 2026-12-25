import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")
df["DateTime"] = pd.to_datetime(df["DateTime"])

# Closing price and moving averages
plt.figure(figsize=(14, 6))

plt.plot(df["DateTime"], df["Close"], label="Close Price")
plt.plot(df["DateTime"], df["SMA_20"], label="SMA 20")
plt.plot(df["DateTime"], df["SMA_50"], label="SMA 50")

plt.title("EUR/USD Price and Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(REPORT_DIR / "moving_averages.png")
plt.show()

# RSI chart
plt.figure(figsize=(14, 5))

plt.plot(df["DateTime"], df["RSI_14"], label="RSI 14")
plt.axhline(70, linestyle="--")
plt.axhline(30, linestyle="--")

plt.title("EUR/USD RSI Indicator")
plt.xlabel("Date")
plt.ylabel("RSI")
plt.legend()
plt.tight_layout()

plt.savefig(REPORT_DIR / "rsi_chart.png")
plt.show()

# MACD chart
plt.figure(figsize=(14, 5))

plt.plot(df["DateTime"], df["MACD"], label="MACD")
plt.plot(df["DateTime"], df["MACD_Signal"], label="Signal Line")

plt.title("EUR/USD MACD Indicator")
plt.xlabel("Date")
plt.ylabel("MACD")
plt.legend()
plt.tight_layout()

plt.savefig(REPORT_DIR / "macd_chart.png")
plt.show()

print("All technical indicator charts saved successfully.")