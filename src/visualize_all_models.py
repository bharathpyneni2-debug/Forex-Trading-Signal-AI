import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT = BASE_DIR / "reports" / "all_models_comparison.csv"
REPORTS = BASE_DIR / "reports"

df = pd.read_csv(INPUT)

# Accuracy comparison
plt.figure(figsize=(10, 6))
plt.bar(df["Model"], df["Accuracy"])
plt.title("Forex Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(REPORTS / "all_models_accuracy.png", dpi=300)
plt.close()

# F1 comparison
plt.figure(figsize=(10, 6))
plt.bar(df["Model"], df["F1_UP"])
plt.title("Forex Model UP F1-Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("UP F1-Score (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(REPORTS / "all_models_f1.png", dpi=300)
plt.close()

# Recall comparison
plt.figure(figsize=(10, 6))
plt.bar(df["Model"], df["Recall_UP"])
plt.title("Forex Model UP Recall Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("UP Recall (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(REPORTS / "all_models_recall.png", dpi=300)
plt.close()

print("All model comparison charts generated successfully.")
print("Saved in reports folder.")