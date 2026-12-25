import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load cleaned trade data
df = pd.read_csv(DATA_DIR / "clean_trade_log.csv")

# Plot trade PnL distribution
plt.figure(figsize=(10, 6))

plt.hist(df["PnL"], bins=30, edgecolor="black")

plt.axvline(0, linestyle="--", label="Break-even")

plt.title("Trade PnL Distribution")
plt.xlabel("Profit and Loss")
plt.ylabel("Number of Trades")
plt.legend()

plt.tight_layout()

plt.savefig(REPORT_DIR / "trade_pnl_distribution.png")

plt.show()

print("Trade PnL chart created successfully.")