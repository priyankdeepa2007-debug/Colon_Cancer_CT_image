
import hashlib
from pathlib import Path
from collections import defaultdict

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

SPLITS = ["train", "val", "test"]
CLASSES = ["cancer", "Non_Cancer"]

print("\n===== GLOBAL IMAGE DUPLICATE CHECK =====")

hash_locations = defaultdict(list)
total_images = 0

for split in SPLITS:
    for class_name in CLASSES:

        folder = DATASET_PATH / split / class_name

        if not folder.exists():
            print("Missing folder:", folder)
            raise SystemExit(1)

        images = list(folder.glob("*.png"))

        print(f"{split}/{class_name}: {len(images)} images")

        for image_path in images:
            sha256 = hashlib.sha256()

            with open(image_path, "rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    sha256.update(chunk)

            image_hash = sha256.hexdigest()

            hash_locations[image_hash].append(
                (split, class_name, image_path.name)
            )

            total_images += 1

# Find identical image contents appearing in multiple locations
duplicate_groups = {
    image_hash: locations
    for image_hash, locations in hash_locations.items()
    if len(locations) > 1
}

print("\n===== RESULTS =====")

print("Total images checked:", total_images)
print("Unique image hashes:", len(hash_locations))
print("Duplicate hash groups:", len(duplicate_groups))

duplicate_copies = sum(
    len(locations) - 1
    for locations in duplicate_groups.values()
)

print("Extra duplicate copies:", duplicate_copies)

if duplicate_groups:
    print("\nFirst 20 duplicate groups:")

    for image_hash, locations in list(duplicate_groups.items())[:20]:
        print("\nHash:", image_hash)

        for split, class_name, filename in locations:
            print(f"  {split}/{class_name}/{filename}")

else:
    print("\nNo exact duplicate images found.")

print("\n===== CHECK COMPLETED =====")
