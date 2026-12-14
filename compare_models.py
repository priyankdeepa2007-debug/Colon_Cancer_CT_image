
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Results obtained from the two model evaluations
data = {
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Original Model": [
        96.72, 99.06, 93.38, 96.14, 99.88
    ],
    "New Model": [
        96.98, 93.66, 99.85, 96.65, 99.89
    ]
}

df = pd.DataFrame(data)

# Save comparison table
csv_path = OUTPUT_DIR / "model_comparison.csv"
df.to_csv(csv_path, index=False)

# Save comparison graph
ax = df.plot(
    x="Metric",
    y=["Original Model", "New Model"],
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Original CNN vs New CNN Model")
ax.set_ylabel("Score (%)")
ax.set_ylim(85, 101)
ax.set_xlabel("Evaluation Metrics")
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

graph_path = OUTPUT_DIR / "model_comparison.png"
plt.savefig(graph_path, dpi=300)
plt.close()

# Save written report
report_path = OUTPUT_DIR / "model_comparison_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("COLON CANCER CT - MODEL COMPARISON\n")
    f.write("=" * 45 + "\n\n")
    f.write(df.to_string(index=False))
    f.write("\n\nINTERPRETATION\n")
    f.write("-" * 45 + "\n")
    f.write(
        "The new model has higher recall, while the original "
        "model has higher precision.\n"
    )
    f.write(
        "The new model identifies more cancer-labelled test images "
        "but also produces more false positives.\n"
    )
    f.write(
        "These are preliminary image-level results. Patient-level "
        "independence has not been verified, so clinical performance "
        "cannot be concluded.\n"
    )

print("MODEL COMPARISON COMPLETED")
print("CSV:", csv_path)
print("Graph:", graph_path)
print("Report:", report_path)
print("\n", df.to_string(index=False))
