
import hashlib
from pathlib import Path
from collections import defaultdict

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

SPLITS = ["train", "val", "test"]
CLASSES = ["cancer", "Non_Cancer"]

hash_locations = defaultdict(list)

print("\n===== DETAILED DUPLICATE ANALYSIS =====")

total_images = 0

# Calculate SHA256 for every image
for split in SPLITS:
    for class_name in CLASSES:

        folder = DATASET_PATH / split / class_name

        if not folder.exists():
            print("ERROR: Missing folder:", folder)
            raise SystemExit(1)

        for image_path in folder.glob("*.png"):

            sha256 = hashlib.sha256()

            with open(image_path, "rb") as file:
                for chunk in iter(
                    lambda: file.read(1024 * 1024), b""
                ):
                    sha256.update(chunk)

            image_hash = sha256.hexdigest()

            hash_locations[image_hash].append({
                "split": split,
                "class": class_name,
                "filename": image_path.name
            })

            total_images += 1

# Keep only duplicate groups
duplicates = {
    image_hash: locations
    for image_hash, locations in hash_locations.items()
    if len(locations) > 1
}

# Categorize duplicate groups
within_folder = {}
cross_split = {}
cross_label = {}

for image_hash, locations in duplicates.items():

    split_names = {item["split"] for item in locations}
    class_names = {item["class"] for item in locations}
    folder_names = {
        (item["split"], item["class"])
        for item in locations
    }

    if len(folder_names) < len(locations):
        within_folder[image_hash] = locations

    if len(split_names) > 1:
        cross_split[image_hash] = locations

    if len(class_names) > 1:
        cross_label[image_hash] = locations

print("\n===== OVERALL RESULTS =====")
print("Total images:", total_images)
print("Unique hashes:", len(hash_locations))
print("Duplicate groups:", len(duplicates))
print(
    "Extra duplicate copies:",
    sum(len(items) - 1 for items in duplicates.values())
)

print("\n===== DUPLICATE CATEGORIES =====")
print("Within-folder duplicate groups:", len(within_folder))
print("Cross-split duplicate groups:", len(cross_split))
print("Cross-label duplicate groups:", len(cross_label))

# Display examples
def show_examples(title, groups, limit=15):
    print(f"\n===== {title} =====")

    if not groups:
        print("None found.")
        return

    for index, (image_hash, locations) in enumerate(
        groups.items()
    ):
        if index >= limit:
            print("Additional groups not displayed.")
            break

        print("\nHash:", image_hash)

        for item in locations:
            print(
                f"  {item['split']}/"
                f"{item['class']}/"
                f"{item['filename']}"
            )

show_examples("WITHIN-FOLDER DUPLICATES", within_folder)
show_examples("CROSS-SPLIT DUPLICATES", cross_split)
show_examples("CROSS-LABEL DUPLICATES", cross_label)

print("\n===== ANALYSIS COMPLETED =====")
