
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "dataset" / "raw"

print("===== COMPLETE DATASET STRUCTURE INSPECTION =====")

extension_counts = Counter()
folder_counts = Counter()

for path in RAW_DIR.rglob("*"):
    if path.is_file():
        extension = path.suffix.lower() or "[no extension]"
        extension_counts[extension] += 1
    elif path.is_dir():
        relative = path.relative_to(RAW_DIR)
        folder_counts[str(relative)] += 1

print("\nFILE COUNTS BY EXTENSION:")

for extension, count in sorted(extension_counts.items()):
    print(f"{extension}: {count}")

print("\nFOLDER STRUCTURE:")

for folder in sorted(folder_counts):
    print(folder)

print("\n===== INSPECTION COMPLETED =====")
