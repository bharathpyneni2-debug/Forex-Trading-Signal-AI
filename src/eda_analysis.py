import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load cleaned data
forex = pd.read_csv(DATA_DIR / "clean_forex_price_data.csv")
mc = pd.read_csv(DATA_DIR / "clean_mc_scenarios.csv")
trades = pd.read_csv(DATA_DIR / "clean_trade_log.csv")

forex["DateTime"] = pd.to_datetime(forex["DateTime"])

# 1. Forex price analysis
print("\nFOREX PRICE ANALYSIS")
print(forex.describe())

# 2. Currency pair analysis
print("\nCURRENCY PAIR COUNTS")
print(forex["PairName"].value_counts())

# 3. Trading performance
print("\nTRADING PERFORMANCE")
print("Total Trades:", len(trades))
print("Total PnL:", trades["PnL"].sum())
print("Average PnL:", trades["PnL"].mean())
print("Winning Trades:", (trades["PnL"] > 0).sum())
print("Losing Trades:", (trades["PnL"] < 0).sum())

# 4. Monte Carlo scenario analysis
print("\nMONTE CARLO ANALYSIS")
print(mc["PortfolioPnL"].describe())

# 5. Forex closing price chart
plt.figure(figsize=(12, 5))
plt.plot(forex["DateTime"], forex["Close"])
plt.title("Forex Closing Price Trend")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(REPORT_DIR / "forex_price_trend.png")
plt.show()

# 6. Trading PnL chart
plt.figure(figsize=(10, 5))
plt.hist(trades["PnL"], bins=20)
plt.title("Trade Profit and Loss Distribution")
plt.xlabel("Profit / Loss")
plt.ylabel("Number of Trades")
plt.tight_layout()
plt.savefig(REPORT_DIR / "trade_pnl_distribution.png")
plt.show()

print("\nEDA completed successfully.")