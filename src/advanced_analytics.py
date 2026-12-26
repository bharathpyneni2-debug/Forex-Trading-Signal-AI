import os
import pandas as pd

# Load datasets
forex = pd.read_csv("outputs/forex_technical_indicators.csv")
trades = pd.read_csv("outputs/clean_trade_log.csv")
mc = pd.read_csv("outputs/clean_mc_scenarios.csv")

os.makedirs("reports", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -------------------------------
# 1. FOREX SIGNAL ANALYTICS
# -------------------------------

total_records = len(forex)

buy_signals = (forex["Signal"] == "BUY").sum()
sell_signals = (forex["Signal"] == "SELL").sum()
hold_signals = (forex["Signal"] == "HOLD").sum()

average_rsi = forex["RSI_14"].mean()
average_spread = forex["Spread"].mean()

buy_percentage = buy_signals / total_records * 100
sell_percentage = sell_signals / total_records * 100
hold_percentage = hold_signals / total_records * 100

# -------------------------------
# 2. TRADE PERFORMANCE ANALYTICS
# -------------------------------

total_trades = len(trades)
total_pnl = trades["PnL"].sum()
average_pnl = trades["PnL"].mean()

winning_trades = (trades["PnL"] > 0).sum()
losing_trades = (trades["PnL"] < 0).sum()

win_rate = (
    winning_trades / total_trades * 100
    if total_trades else 0
)

# Pair-level performance attribution
pair_performance = trades.groupby("PairName").agg(
    Trade_Count=("PnL", "count"),
    Total_PnL=("PnL", "sum"),
    Average_PnL=("PnL", "mean")
).reset_index()

# -------------------------------
# 3. MONTE CARLO RISK ANALYTICS
# -------------------------------

portfolio_pnl = mc["PortfolioPnL"].dropna()

mean_pnl = portfolio_pnl.mean()
median_pnl = portfolio_pnl.median()

var_95 = portfolio_pnl.quantile(0.05)

cvar_95 = portfolio_pnl[
    portfolio_pnl <= var_95
].mean()

loss_scenarios = (portfolio_pnl < 0).sum()

loss_probability = (
    loss_scenarios / len(portfolio_pnl) * 100
    if len(portfolio_pnl) else 0
)

# -------------------------------
# 4. SAVE ANALYTICS
# -------------------------------

metrics = {
    "Metric": [
        "Total Forex Records",
        "BUY Signals",
        "SELL Signals",
        "HOLD Signals",
        "BUY Percentage",
        "SELL Percentage",
        "HOLD Percentage",
        "Average RSI",
        "Average Spread",
        "Total Trades",
        "Total Trade PnL",
        "Average Trade PnL",
        "Winning Trades",
        "Losing Trades",
        "Win Rate Percentage",
        "Monte Carlo Mean PnL",
        "Monte Carlo Median PnL",
        "Monte Carlo VaR 95",
        "Monte Carlo CVaR 95",
        "Monte Carlo Loss Probability"
    ],
    "Value": [
        total_records,
        buy_signals,
        sell_signals,
        hold_signals,
        buy_percentage,
        sell_percentage,
        hold_percentage,
        average_rsi,
        average_spread,
        total_trades,
        total_pnl,
        average_pnl,
        winning_trades,
        losing_trades,
        win_rate,
        mean_pnl,
        median_pnl,
        var_95,
        cvar_95,
        loss_probability
    ]
}

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    "outputs/advanced_analytics_metrics.csv",
    index=False
)

pair_performance.to_csv(
    "outputs/pair_performance.csv",
    index=False
)

# -------------------------------
# 5. DISPLAY RESULTS
# -------------------------------

print("\nADVANCED ANALYTICS RESULTS")
print("=" * 45)

print(metrics_df.to_string(index=False))

print("\nPAIR PERFORMANCE")
print(pair_performance.to_string(index=False))

print("\nFiles saved:")
print("outputs/advanced_analytics_metrics.csv")
print("outputs/pair_performance.csv")

print("\nAdvanced analytics completed.")