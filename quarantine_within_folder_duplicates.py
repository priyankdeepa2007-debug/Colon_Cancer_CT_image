

import hashlib
import shutil
from pathlib import Path
from collections import defaultdict

# Dataset location
DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

# Quarantine location
QUARANTINE_PATH = Path(
    "dataset/quarantine_within_folder_duplicates"
)

SPLITS = ["train", "val", "test"]
CLASSES = ["cancer", "Non_Cancer"]

# False means duplicate files will be moved
DRY_RUN = False


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():

    print("\n===== SAFE DUPLICATE QUARANTINE =====")

    if not DATASET_PATH.exists():
        print("ERROR: Dataset folder not found.")
        return

    hash_groups = defaultdict(list)

    # Calculate image hashes
    for split in SPLITS:
        for class_name in CLASSES:

            folder = DATASET_PATH / split / class_name

            if not folder.exists():
                print("Missing folder:", folder)
                return

            for image in folder.glob("*.png"):
                image_hash = calculate_hash(image)
                hash_groups[image_hash].append(image)

    # Find duplicate groups
    duplicate_groups = [
        paths for paths in hash_groups.values()
        if len(paths) > 1
    ]

    files_to_move = []

    # Identify duplicates within the same folder
    for group in duplicate_groups:

        parent_folders = {path.parent for path in group}

        if len(parent_folders) != 1:
            print("\nWARNING: Duplicate group spans folders.")

            for path in group:
                print(path)

            print("This group will NOT be moved.")
            continue

        # Keep one copy and move the remaining copies
        group = sorted(group, key=lambda path: path.name)

        files_to_move.extend(group[1:])

    print("\nDuplicate groups found:", len(duplicate_groups))
    print("Extra copies identified:", len(files_to_move))

    if DRY_RUN:
        print("\nDRY RUN MODE")
        print("No files have been moved.")
        return

    # Create quarantine folder
    QUARANTINE_PATH.mkdir(parents=True, exist_ok=True)

    moved = 0

    # Move duplicate files
    for source in files_to_move:

        relative_path = source.relative_to(DATASET_PATH)
        destination = QUARANTINE_PATH / relative_path

        destination.parent.mkdir(parents=True, exist_ok=True)

        # Never overwrite an existing file
        if destination.exists():
            print("Destination already exists. Skipping:", destination)
            continue

        shutil.move(str(source), str(destination))
        moved += 1

    print("\n===== QUARANTINE COMPLETED =====")
    print("Files moved:", moved)
    print("Quarantine location:", QUARANTINE_PATH.resolve())
    print("Original duplicate copies are preserved in quarantine.")


if __name__ == "__main__":
    main()
