
from pathlib import Path
from collections import defaultdict
import hashlib

BASE = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/"
    "Split_Data/Split_Data"
)

splits = ["train", "val", "test"]
classes = ["cancer", "Non_Cancer"]

hash_locations = defaultdict(list)

print("\n===== DATA LEAKAGE CHECK =====")

for split in splits:

    for category in classes:

        folder = BASE / split / category

        if not folder.exists():
            print("Missing:", folder)
            continue

        files = list(folder.glob("*.png"))

        print(f"\n{split} - {category}: {len(files)} images")

        for file in files:

            digest = hashlib.sha256(file.read_bytes()).hexdigest()

            hash_locations[digest].append(
                (split, category, file.name)
            )

# Check duplicate images across splits
cross_split = []

for digest, locations in hash_locations.items():

    split_names = {item[0] for item in locations}

    if len(split_names) > 1:
        cross_split.append(locations)

print("\n===== RESULTS =====")

print("Unique image hashes:", len(hash_locations))

print("Duplicate groups across splits:", len(cross_split))

for group in cross_split[:10]:
    print("Duplicate:", group)

print("\n===== CHECK COMPLETED =====")
