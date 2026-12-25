import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

df = pd.read_csv(REPORT_DIR / "model_comparison.csv")

# Accuracy comparison
plt.figure(figsize=(9, 5))

plt.bar(df["Model"], df["Accuracy"] * 100)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "model_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# UP F1-score comparison
plt.figure(figsize=(9, 5))

plt.bar(df["Model"], df["UP_F1"])

plt.title("UP Movement F1-Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("UP F1-Score")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "model_f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Model comparison charts generated successfully.")
print("Saved in reports folder.")