

import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score

from model import ColonCancerCNN


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset" / "raw"
    / "ColonCancerCT-2025 A Dataset of Abdominal CT Scans"
    / "Split_Data" / "Split_Data"
)

MODEL_PATH = PROJECT_DIR / "models" / "best_model_history.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

print("===== NEW MODEL ROC CURVE =====")

test_dataset = datasets.ImageFolder(
    DATASET_DIR / "test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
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

labels_all = []
probabilities_all = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        labels_all.extend(labels.numpy())

        probabilities_all.extend(
            probabilities[:, 1].cpu().numpy()
        )

fpr, tpr, thresholds = roc_curve(
    labels_all,
    probabilities_all,
    pos_label=1
)

auc = roc_auc_score(
    labels_all,
    probabilities_all
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"New CNN Model (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - New CNN Model")

plt.legend()
plt.grid(True)

plt.tight_layout()

output_path = OUTPUT_DIR / "roc_curve_new_model.png"

plt.savefig(output_path, dpi=300)

plt.close()

print("ROC-AUC:", round(auc, 4))
print("Saved:", output_path)
print("===== COMPLETED =====")

