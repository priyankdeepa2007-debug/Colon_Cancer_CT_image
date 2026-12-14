

import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from torchvision import datasets, transforms


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR
    / "dataset"
    / "raw"
    / "ColonCancerCT-2025 A Dataset of Abdominal CT Scans"
    / "Split_Data"
    / "Split_Data"
    / "train"
)

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "dataset_visualization.png"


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
# 3. LOAD DATASET
# ==========================================

dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=transform
)

print("===== DATASET VISUALIZATION =====")
print("Class mapping:", dataset.class_to_idx)
print("Total images:", len(dataset))


# ==========================================
# 4. SELECT SAMPLES
# ==========================================

random.seed(42)

fig, axes = plt.subplots(2, 4, figsize=(12, 7))

for row, (class_name, class_index) in enumerate(
    dataset.class_to_idx.items()
):

    indices = [
        i for i, (_, label) in enumerate(dataset.samples)
        if label == class_index
    ]

    selected = random.sample(indices, min(4, len(indices)))

    for col, index in enumerate(selected):

        image, label = dataset[index]

        image = image.squeeze(0)
        image = image * 0.5 + 0.5

        axes[row, col].imshow(image.numpy(), cmap="gray")
        axes[row, col].set_title(
            f"{class_name}\nLabel: {label}"
        )
        axes[row, col].axis("off")

    for col in range(len(selected), 4):
        axes[row, col].axis("off")


# ==========================================
# 5. SAVE VISUALIZATION
# ==========================================

plt.suptitle("Colon Cancer CT Dataset Samples")
plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nVisualization saved successfully!")
print("File location:", OUTPUT_FILE)
print("\n===== VISUALIZATION COMPLETED =====")
