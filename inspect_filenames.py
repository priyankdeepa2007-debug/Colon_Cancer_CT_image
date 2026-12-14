
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "raw"
    / "ColonCancerCT-2025 A Dataset of Abdominal CT Scans"
    / "Split_Data"
    / "Split_Data"
)

print("===== IMAGE FILENAME INSPECTION =====")

for split in ["train", "val", "test"]:
    print(f"\n--- {split.upper()} ---")

    for class_name in ["cancer", "Non_Cancer"]:
        folder = DATASET_DIR / split / class_name

        print(f"\nClass: {class_name}")

        if not folder.exists():
            print("Folder not found:", folder)
            continue

        files = sorted(folder.iterdir())

        print("Total images:", len(files))
        print("First 15 filenames:")

        for file in files[:15]:
            print(file.name)

print("\n===== INSPECTION COMPLETED =====")
