import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "mc_scenarios.csv")

pnl = df["PortfolioPnL"]

# Plot 1: Portfolio PnL Distribution
plt.figure(figsize=(10, 6))
plt.hist(pnl, bins=40, edgecolor="black")
plt.axvline(pnl.quantile(0.05), linestyle="--",
            label="5% VaR threshold")

plt.title("Monte Carlo Portfolio PnL Distribution")
plt.xlabel("Portfolio PnL")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(REPORT_DIR / "monte_carlo_distribution.png")
plt.show()

# Plot 2: Scenario PnL
plt.figure(figsize=(10, 6))
plt.plot(df.index + 1, pnl)
plt.axhline(0, linestyle="--")

plt.title("Monte Carlo Scenario Portfolio PnL")
plt.xlabel("Scenario Number")
plt.ylabel("Portfolio PnL")
plt.tight_layout()

plt.savefig(REPORT_DIR / "monte_carlo_scenarios.png")
plt.show()

print("Monte Carlo visualizations completed.")
print("Charts saved in reports folder.")