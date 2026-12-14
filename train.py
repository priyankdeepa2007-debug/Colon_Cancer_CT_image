

import torch
import torch.nn as nn
import torch.optim as optim
import csv
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Separate filenames preserve the original model.
MODEL_PATH = MODEL_DIR / "best_model_history.pth"
HISTORY_PATH = OUTPUT_DIR / "training_history.csv"

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_WORKERS = 0

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("===== COLON CANCER CNN TRAINING =====")
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. TRANSFORMATIONS
# ==========================================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ==========================================
# 3. LOAD DATASETS
# ==========================================

train_dataset = datasets.ImageFolder(
    DATASET_DIR / "train",
    transform=transform
)

val_dataset = datasets.ImageFolder(
    DATASET_DIR / "val",
    transform=transform
)

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Class mappings differ!")

print("\nClass mapping:", train_dataset.class_to_idx)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ==========================================
# 4. DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)


# ==========================================
# 5. CREATE MODEL
# ==========================================

model = ColonCancerCNN(num_classes=2).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 6. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    return running_loss / total, 100 * correct / total


# ==========================================
# 7. VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    return running_loss / total, 100 * correct / total


# ==========================================
# 8. TRAINING HISTORY
# ==========================================

history = {
    "epoch": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_val_loss = float("inf")


# ==========================================
# 9. TRAINING LOOP
# ==========================================

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    history["epoch"].append(epoch + 1)
    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "class_to_idx": train_dataset.class_to_idx
            },
            MODEL_PATH
        )

        print("New best model saved!")


# ==========================================
# 10. SAVE TRAINING HISTORY CSV
# ==========================================

with open(HISTORY_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    ])

    for i in range(EPOCHS):

        writer.writerow([
            history["epoch"][i],
            history["train_loss"][i],
            history["train_accuracy"][i],
            history["val_loss"][i],
            history["val_accuracy"][i]
        ])

print("\nTraining history CSV saved!")


# ==========================================
# 11. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    history["epoch"],
    history["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    history["epoch"],
    history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    history["epoch"],
    history["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    history["epoch"],
    history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. COMPLETION
# ==========================================

print("\n===== TRAINING COMPLETED =====")

print("Best validation loss:", best_val_loss)

print("New model:", MODEL_PATH)
print("History CSV:", HISTORY_PATH)

print("Accuracy graph:", OUTPUT_DIR / "training_accuracy.png")
print("Loss graph:", OUTPUT_DIR / "training_loss.png")
