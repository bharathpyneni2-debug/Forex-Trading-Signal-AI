import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"
OUTPUT_DIR = BASE_DIR / "outputs"

comparison = pd.read_csv(REPORT_DIR / "model_comparison.csv")
monte_carlo = pd.read_csv(OUTPUT_DIR / "monte_carlo_results.csv")
backtest = pd.read_csv(OUTPUT_DIR / "backtest_results.csv")

print("\n" + "=" * 55)
print("FOREX TRADING SIGNAL AI AGENT - FINAL SUMMARY")
print("=" * 55)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

best_model = comparison.loc[comparison["UP_F1"].idxmax()]

print("\nBEST MODEL")
print("Model:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"] * 100, 2), "%")
print("UP F1-score:", round(best_model["UP_F1"], 4))

print("\nBACKTEST RESULTS")
print("Trading periods:", len(backtest))
print("Total return (%):", round(backtest["Strategy_Return"].sum() * 100, 4))

print("\nMONTE CARLO RISK ANALYSIS")
print(monte_carlo.to_string(index=False))

summary_path = REPORT_DIR / "final_project_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:
    file.write("FOREX TRADING SIGNAL AI AGENT - FINAL SUMMARY\n\n")
    file.write("MODEL COMPARISON\n")
    file.write(comparison.to_string(index=False))
    file.write("\n\nBEST MODEL\n")
    file.write(best_model.to_string())
    file.write("\n\nBACKTEST RESULTS\n")
    file.write(f"Trading periods: {len(backtest)}\n")
    file.write(f"Total return (%): {backtest['Strategy_Return'].sum() * 100:.4f}\n")
    file.write("\nMONTE CARLO RISK ANALYSIS\n")
    file.write(monte_carlo.to_string(index=False))

print("\nFinal summary saved:", summary_path)
print("\nStep 28 completed.")