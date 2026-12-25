import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load Monte Carlo scenarios
df = pd.read_csv(DATA_DIR / "mc_scenarios.csv")

pnl = df["PortfolioPnL"]

# Calculate risk metrics
confidence_level = 0.95

var_95 = np.percentile(pnl, 5)
cvar_95 = pnl[pnl <= var_95].mean()

mean_pnl = pnl.mean()
median_pnl = pnl.median()
worst_loss = pnl.min()
best_profit = pnl.max()

# Probability of loss
loss_probability = (pnl < 0).mean() * 100

print("\nMONTE CARLO RISK ANALYSIS")
print("-----------------------------")
print("Total scenarios:", len(df))
print("Average Portfolio PnL:", round(mean_pnl, 2))
print("Median Portfolio PnL:", round(median_pnl, 2))
print("95% VaR:", round(var_95, 2))
print("95% CVaR:", round(cvar_95, 2))
print("Worst Scenario:", round(worst_loss, 2))
print("Best Scenario:", round(best_profit, 2))
print("Probability of Loss (%):", round(loss_probability, 2))

# Save scenario risk results
df.to_csv(OUTPUT_DIR / "monte_carlo_results.csv", index=False)

print("\nMonte Carlo analysis completed.")
print("Results saved in outputs folder.")