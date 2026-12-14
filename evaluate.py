

import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import csv

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from model import ColonCancerCNN


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "raw"
    / "ColonCancerCT-2025 A Dataset of Abdominal CT Scans"
    / "Split_Data"
    / "Split_Data"
)

# Evaluate the NEW model
MODEL_PATH = PROJECT_DIR / "models" / "best_model_history.pth"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("===== NEW CNN MODEL EVALUATION =====")
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. IMAGE TRANSFORMATIONS
# ==========================================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ==========================================
# 3. LOAD TEST DATASET
# ==========================================

test_dataset = datasets.ImageFolder(
    DATASET_DIR / "test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nClass mapping:", test_dataset.class_to_idx)
print("Test images:", len(test_dataset))


# ==========================================
# 4. LOAD NEW TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

if checkpoint["class_to_idx"] != test_dataset.class_to_idx:
    raise ValueError("Class mapping mismatch!")

model = ColonCancerCNN(num_classes=2).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nNew model loaded successfully!")
print("Best checkpoint epoch:", checkpoint["epoch"])


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())

        all_probabilities.extend(
            probabilities[:, 1].cpu().numpy()
        )


# ==========================================
# 6. CALCULATE PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)

auc = roc_auc_score(
    all_labels,
    all_probabilities
)

print("\n===== NEW MODEL TEST RESULTS =====")

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Precision:     {precision * 100:.2f}%")
print(f"Recall:        {recall * 100:.2f}%")
print(f"F1-Score:      {f1 * 100:.2f}%")
print(f"ROC-AUC:       {auc:.4f}")


# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

class_names = [
    name
    for name, index in sorted(
        test_dataset.class_to_idx.items(),
        key=lambda item: item[1]
    )
]

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
)

print("\n===== CLASSIFICATION REPORT =====")
print(report)

report_path = OUTPUT_DIR / "classification_report_new_model.txt"

with open(report_path, "w") as file:
    file.write(report)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

print("\n===== CONFUSION MATRIX =====")
print(cm)

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, cmap="Blues")

ax.set_title("New CNN Model - Test Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(class_names)
ax.set_yticklabels(class_names)

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

fig.colorbar(image, ax=ax)

plt.tight_layout()

confusion_path = OUTPUT_DIR / "confusion_matrix_new_model.png"

plt.savefig(
    confusion_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nNew confusion matrix saved:")
print(confusion_path)


# ==========================================
# 9. SAVE METRICS CSV
# ==========================================

metrics_path = OUTPUT_DIR / "test_metrics_new_model.csv"

with open(metrics_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])

    writer.writerow(["Accuracy", accuracy])
    writer.writerow(["Precision", precision])
    writer.writerow(["Recall", recall])
    writer.writerow(["F1-Score", f1])
    writer.writerow(["ROC-AUC", auc])


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n===== NEW MODEL EVALUATION COMPLETED =====")

print("Evaluated model:", MODEL_PATH)
print("Metrics CSV:", metrics_path)
print("Classification report:", report_path)
print("Confusion matrix:", confusion_path)
