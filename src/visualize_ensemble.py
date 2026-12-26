import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Load ensemble predictions
df = pd.read_csv("outputs/ensemble_predictions.csv")

os.makedirs("reports", exist_ok=True)

# 1. Confusion Matrix
plt.figure(figsize=(7, 5))

ConfusionMatrixDisplay.from_predictions(
    df["Actual"],
    df["Predicted"],
    display_labels=["DOWN", "UP"],
    cmap="Blues"
)

plt.title("Random Forest + XGBoost Ensemble")
plt.savefig("reports/ensemble_confusion_matrix.png",
            dpi=300, bbox_inches="tight")
plt.close()

# 2. Actual vs Predicted
plt.figure(figsize=(10, 5))

plt.plot(df["Actual"].values, label="Actual", alpha=0.8)
plt.plot(df["Predicted"].values, label="Predicted", alpha=0.8)

plt.title("Actual vs Predicted Forex Direction")
plt.xlabel("Test Record")
plt.ylabel("Direction (0=DOWN, 1=UP)")
plt.legend()
plt.grid(True)

plt.savefig("reports/ensemble_predictions.png",
            dpi=300, bbox_inches="tight")
plt.close()

# 3. Probability Distribution
plt.figure(figsize=(8, 5))

plt.hist(df["Probability_UP"], bins=20, edgecolor="black")
plt.title("Ensemble UP Probability Distribution")
plt.xlabel("Probability of UP")
plt.ylabel("Frequency")
plt.grid(axis="y")

plt.savefig("reports/ensemble_probability.png",
            dpi=300, bbox_inches="tight")
plt.close()

print("Ensemble charts generated successfully.")
print("Saved in reports folder.")