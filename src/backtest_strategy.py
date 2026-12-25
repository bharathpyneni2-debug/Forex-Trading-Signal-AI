import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"

df = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")

df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

# Calculate next-period price return
df["Market_Return"] = df["Close"].pct_change().shift(-1)

# Convert signals into positions
df["Position"] = df["Signal"].map({
    "BUY": 1,
    "SELL": -1,
    "HOLD": 0
})

# Calculate strategy returns
df["Strategy_Return"] = (
    df["Position"] * df["Market_Return"]
)

# Calculate cumulative returns
df["Cumulative_Market_Return"] = (
    1 + df["Market_Return"].fillna(0)
).cumprod() - 1

df["Cumulative_Strategy_Return"] = (
    1 + df["Strategy_Return"].fillna(0)
).cumprod() - 1

# Performance metrics
total_return = df["Cumulative_Strategy_Return"].iloc[-1] * 100

winning_periods = (df["Strategy_Return"] > 0).sum()
losing_periods = (df["Strategy_Return"] < 0).sum()

print("\nBACKTEST RESULTS")
print("-----------------------------")
print("Total trading periods:", len(df) - 1)
print("Total return (%):", round(total_return, 4))
print("Winning periods:", winning_periods)
print("Losing periods:", losing_periods)
print("BUY signals:", (df["Signal"] == "BUY").sum())
print("SELL signals:", (df["Signal"] == "SELL").sum())

# Save results
output_file = DATA_DIR / "backtest_results.csv"
df.to_csv(output_file, index=False)

print("\nBacktest results saved:", output_file)