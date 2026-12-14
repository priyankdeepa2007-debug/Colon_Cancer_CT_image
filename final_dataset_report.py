
from pathlib import Path

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

splits = ["train", "val", "test"]
classes = ["cancer", "Non_Cancer"]

print("\n===== FINAL DATASET REPORT =====")

grand_total = 0

for split in splits:

    print(f"\n--- {split.upper()} ---")

    split_total = 0

    for class_name in classes:

        folder = DATASET_PATH / split / class_name

        if not folder.exists():
            print("Missing folder:", folder)
            continue

        images = [
            file for file in folder.iterdir()
            if file.suffix.lower() in [".png", ".jpg", ".jpeg"]
        ]

        count = len(images)

        print(f"{class_name}: {count}")

        split_total += count

    print("Split total:", split_total)

    grand_total += split_total

print("\n===== FINAL SUMMARY =====")
print("Total remaining images:", grand_total)

print("\n===== REPORT COMPLETED =====")
