import os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/pair_risk_metrics.csv")

os.makedirs("reports", exist_ok=True)

# 1. Total PnL by currency pair
plt.figure(figsize=(9, 5))
plt.bar(df["PairName"], df["Total_PnL"])
plt.title("Total PnL by Currency Pair")
plt.xlabel("Currency Pair")
plt.ylabel("Total PnL")
plt.axhline(0, linewidth=1)
plt.tight_layout()
plt.savefig("reports/pair_total_pnl.png", dpi=300)
plt.close()

# 2. Profit factor comparison
plt.figure(figsize=(9, 5))
plt.bar(df["PairName"], df["Profit_Factor"])
plt.axhline(1, linestyle="--", label="Break-even")
plt.title("Profit Factor by Currency Pair")
plt.xlabel("Currency Pair")
plt.ylabel("Profit Factor")
plt.legend()
plt.tight_layout()
plt.savefig("reports/pair_profit_factor.png", dpi=300)
plt.close()

# 3. Maximum drawdown comparison
plt.figure(figsize=(9, 5))
plt.bar(df["PairName"], df["Max_Drawdown"])
plt.title("Maximum Drawdown by Currency Pair")
plt.xlabel("Currency Pair")
plt.ylabel("Maximum Drawdown")
plt.tight_layout()
plt.savefig("reports/pair_max_drawdown.png", dpi=300)
plt.close()

# 4. PnL volatility comparison
plt.figure(figsize=(9, 5))
plt.bar(df["PairName"], df["PnL_Volatility"])
plt.title("PnL Volatility by Currency Pair")
plt.xlabel("Currency Pair")
plt.ylabel("PnL Standard Deviation")
plt.tight_layout()
plt.savefig("reports/pair_pnl_volatility.png", dpi=300)
plt.close()

print("Currency pair risk charts generated successfully.")
print("Saved in reports folder.")