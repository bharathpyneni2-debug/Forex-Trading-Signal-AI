import os
import pandas as pd
import numpy as np

# Load trade log
df = pd.read_csv("outputs/clean_trade_log.csv")

os.makedirs("outputs", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Convert exit date
df["ExitDateTime"] = pd.to_datetime(
    df["ExitDateTime"], errors="coerce"
)

# Keep records with valid PnL and pair
df = df.dropna(subset=["PairName", "PnL"]).copy()

results = []

# Analyse each currency pair
for pair, group in df.groupby("PairName"):

    group = group.sort_values("ExitDateTime")
    pnl = group["PnL"]

    total_trades = len(group)
    total_pnl = pnl.sum()

    winning = pnl[pnl > 0]
    losing = pnl[pnl < 0]

    win_rate = (
        len(winning) / total_trades * 100
        if total_trades else 0
    )

    gross_profit = winning.sum()
    gross_loss = abs(losing.sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf if gross_profit > 0 else 0
    )

    # Cumulative PnL and drawdown
    cumulative_pnl = pnl.cumsum()
    running_peak = cumulative_pnl.cummax()
    drawdown = cumulative_pnl - running_peak
    max_drawdown = drawdown.min()

    pnl_volatility = pnl.std()

    results.append({
        "PairName": pair,
        "Trade_Count": total_trades,
        "Total_PnL": total_pnl,
        "Win_Rate_Percent": win_rate,
        "Profit_Factor": profit_factor,
        "PnL_Volatility": pnl_volatility,
        "Max_Drawdown": max_drawdown
    })

# Create results table
risk_df = pd.DataFrame(results)

# Identify worst-performing pair
risk_df = risk_df.sort_values(
    "Total_PnL"
).reset_index(drop=True)

worst_pair = risk_df.iloc[0]["PairName"]

# Save results
risk_df.to_csv(
    "outputs/pair_risk_metrics.csv",
    index=False
)

print("\nCURRENCY PAIR RISK ANALYSIS")
print("=" * 55)
print(risk_df.to_string(index=False))

print("\nWORST PERFORMING PAIR:", worst_pair)

print("\nSaved:")
print("outputs/pair_risk_metrics.csv")
print("\nPair risk analysis completed.")