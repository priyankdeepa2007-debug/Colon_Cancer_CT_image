
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_DIR
    / "dataset"
    / "raw"
    / "ColonCancerCT-2025 A Dataset of Abdominal CT Scans"
    / "Book1.csv"
)

df = pd.read_csv(CSV_PATH)

print("===== PATIENT METADATA INSPECTION =====")

print("\nCSV shape:")
print(df.shape)

print("\nColumn names:")
for column in df.columns:
    print("-", repr(column))

print("\nFirst 10 records:")
print(df.head(10).to_string(index=False))

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nUnique patient IDs:")
if "Patient ID" in df.columns:
    print(df["Patient ID"].nunique())
else:
    print("Patient ID column not found. Check the column names above.")

print("\n===== INSPECTION COMPLETED =====")
