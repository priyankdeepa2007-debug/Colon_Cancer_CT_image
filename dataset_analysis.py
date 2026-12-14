
import pandas as pd
from pathlib import Path
from collections import Counter

# Dataset location
BASE = Path("dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans")

# CSV location
csv_path = Path("dataset/metadata/Book1.csv")

print("\n========== COLON CT DATASET ANALYSIS ==========\n")

# 1. Read CSV
df = pd.read_csv(csv_path)

print("CSV INFORMATION")
print("-------------------------")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isnull().sum())

# 2. Analyze image folders
print("\nIMAGE DISTRIBUTION")
print("-------------------------")

split_path = BASE / "Split_Data" / "Split_Data"

for split in ["train", "val", "test"]:

    print(f"\n{split.upper()} DATA")

    for category in ["cancer", "Non_Cancer"]:

        folder = split_path / split / category

        if folder.exists():

            images = [
                f for f in folder.iterdir()
                if f.suffix.lower() in [".png", ".jpg", ".jpeg"]
            ]

            print(category, ":", len(images))

        else:
            print(category, ": Folder not found")

print("\n========== ANALYSIS COMPLETED ==========")
