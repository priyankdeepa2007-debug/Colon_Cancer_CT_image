
from pathlib import Path

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

splits = ["train", "val", "test"]
classes = ["cancer", "Non_Cancer"]

print("\n===== CT IMAGE FILENAME INSPECTION =====")

if not DATASET_PATH.exists():
    print("ERROR: Dataset folder not found!")
    raise SystemExit(1)

for split in splits:
    print(f"\n===== {split.upper()} =====")

    for class_name in classes:
        folder = DATASET_PATH / split / class_name

        if not folder.exists():
            print(f"\nFolder missing: {folder}")
            continue

        images = sorted([
            file for file in folder.iterdir()
            if file.is_file()
        ])

        print(f"\nClass: {class_name}")
        print("Total images:", len(images))

        print("First 15 filenames:")

        for image in images[:15]:
            print(" ", image.name)

print("\n===== INSPECTION COMPLETED =====")
