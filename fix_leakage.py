
from pathlib import Path
from collections import defaultdict
import hashlib
import shutil

BASE = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/"
    "Split_Data/Split_Data"
)

QUARANTINE = Path("dataset/quarantine")

splits = ["train", "val", "test"]
classes = ["cancer", "Non_Cancer"]

hash_locations = defaultdict(list)

# Find duplicate images
for split in splits:
    for category in classes:

        folder = BASE / split / category

        for file in folder.glob("*.png"):

            digest = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()

            hash_locations[digest].append(
                (split, category, file)
            )

# Identify duplicates across different splits
duplicate_groups = []

for digest, locations in hash_locations.items():

    split_names = {item[0] for item in locations}

    if len(split_names) > 1:
        duplicate_groups.append(locations)

# Move duplicate copies to quarantine
moved = 0

for group in duplicate_groups:

    # Keep one copy in its original location
    for split, category, file in group[1:]:

        destination = (
            QUARANTINE / split / category / file.name
        )

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.move(str(file), str(destination))

        moved += 1

print("\n===== LEAKAGE CLEANUP COMPLETED =====")
print("Duplicate groups:", len(duplicate_groups))
print("Images moved to quarantine:", moved)
print("Original images preserved in quarantine.")
