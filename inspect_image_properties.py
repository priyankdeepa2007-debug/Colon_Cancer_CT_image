
from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

splits = ["train", "val", "test"]
classes = ["cancer", "Non_Cancer"]

extensions = {".png", ".jpg", ".jpeg"}

print("\n===== IMAGE PROPERTY INSPECTION =====")

dimension_counts = Counter()
mode_counts = Counter()

total_images = 0
corrupted_images = []

for split in splits:
    for class_name in classes:

        folder = DATASET_PATH / split / class_name

        if not folder.exists():
            print("Missing folder:", folder)
            continue

        for image_path in folder.iterdir():

            if image_path.suffix.lower() not in extensions:
                continue

            total_images += 1

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    dimension_counts[img.size] += 1
                    mode_counts[img.mode] += 1

            except Exception as error:
                corrupted_images.append(str(image_path))

print("\nTotal images inspected:", total_images)

print("\nImage dimensions:")
for dimensions, count in dimension_counts.most_common():
    print(dimensions, ":", count)

print("\nImage modes:")
for mode, count in mode_counts.items():
    print(mode, ":", count)

print("\nCorrupted images:", len(corrupted_images))

for image in corrupted_images[:20]:
    print(image)

print("\n===== INSPECTION COMPLETED =====")
