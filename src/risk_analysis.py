import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"

df = pd.read_csv(DATA_DIR / "backtest_results.csv")

returns = df["Strategy_Return"].dropna()

# Cumulative equity curve
equity = (1 + returns).cumprod()

# Maximum drawdown
running_peak = equity.cummax()
drawdown = (equity - running_peak) / running_peak
max_drawdown = drawdown.min() * 100

# Annualized volatility
annual_volatility = returns.std() * np.sqrt(24 * 252) * 100

# Sharpe ratio (assuming zero risk-free rate)
sharpe_ratio = (
    returns.mean() / returns.std() * np.sqrt(24 * 252)
    if returns.std() != 0 else 0
)

# Win rate among active trades
active_returns = returns[returns != 0]
win_rate = (
    (active_returns > 0).mean() * 100
    if len(active_returns) > 0 else 0
)

print("\nRISK ANALYSIS RESULTS")
print("-----------------------------")
print("Maximum Drawdown (%):", round(max_drawdown, 4))
print("Annualized Volatility (%):", round(annual_volatility, 4))
print("Sharpe Ratio:", round(sharpe_ratio, 4))
print("Active-period Win Rate (%):", round(win_rate, 2))
print("Active periods:", len(active_returns))

print("\nRisk analysis completed.")