
from pathlib import Path

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

SPLITS = ["train", "val", "test"]
CLASSES = ["cancer", "Non_Cancer"]

print("\n===== FILENAME OVERLAP CHECK =====")

# Store filenames separately for each class and split
files = {}

for class_name in CLASSES:
    files[class_name] = {}

    for split in SPLITS:
        folder = DATASET_PATH / split / class_name

        if not folder.exists():
            print("ERROR: Missing folder:", folder)
            raise SystemExit(1)

        filenames = {
            file.name
            for file in folder.iterdir()
            if file.is_file()
        }

        files[class_name][split] = filenames

# Compare the same class across different splits
for class_name in CLASSES:
    print(f"\n===== CLASS: {class_name} =====")

    train = files[class_name]["train"]
    val = files[class_name]["val"]
    test = files[class_name]["test"]

    train_val = train & val
    train_test = train & test
    val_test = val & test

    print("Train and Validation overlap:", len(train_val))
    print("Train and Test overlap:", len(train_test))
    print("Validation and Test overlap:", len(val_test))

    if train_val:
        print("Examples:", sorted(train_val)[:10])

    if train_test:
        print("Examples:", sorted(train_test)[:10])

    if val_test:
        print("Examples:", sorted(val_test)[:10])

# Check whether filename numbers are reused across classes
print("\n===== CROSS-CLASS FILENAME CHECK =====")

for split in SPLITS:
    cancer = files["cancer"][split]
    non_cancer = files["Non_Cancer"][split]

    common = cancer & non_cancer

    print(f"\n{split.upper()}:")
    print("Same filenames in both classes:", len(common))

    if common:
        print("Examples:", sorted(common)[:10])

print("\n===== CHECK COMPLETED =====")
