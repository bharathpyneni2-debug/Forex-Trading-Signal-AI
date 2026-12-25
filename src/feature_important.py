import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load saved model package
saved_data = joblib.load(
    MODEL_DIR / "forex_random_forest.pkl"
)

# Extract actual model and feature names
model = saved_data["model"]
features = saved_data["features"]

# Feature importance
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print("-" * 40)
print(importance_df.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Forex Random Forest Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

# Save graph
graph_path = REPORT_DIR / "feature_importance.png"

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFeature importance analysis completed.")
print("Graph saved:", graph_path)