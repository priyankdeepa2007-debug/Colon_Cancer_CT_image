

import pandas as pd
from pathlib import Path

# Dataset metadata CSV location
CSV_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Book1.csv"
)

# Check whether CSV exists
if not CSV_PATH.exists():
    print("ERROR: CSV file not found!")
    print("Expected location:", CSV_PATH.resolve())
    raise SystemExit(1)

# Read CSV
df = pd.read_csv(CSV_PATH)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("\n===== PATIENT METADATA INSPECTION =====")

# Total records
print("\nTotal records:", len(df))

# Display column names
print("\nColumn names:")
for col in df.columns:
    print(repr(col))

# Display first 10 records
print("\nFirst 10 records:")
print(df.head(10).to_string(index=False))

# Patient ID inspection
if "Patient ID" in df.columns:
    print("\nUnique patient IDs:", df["Patient ID"].nunique())

    print(
        "Duplicate patient ID records:",
        df["Patient ID"].duplicated().sum()
    )
else:
    print("\nPatient ID column was not found.")

# Diagnosis inspection
# Note: The original CSV uses "Diagonosis"
diagnosis_column = "Diagonosis"

if diagnosis_column in df.columns:
    print("\nDiagnosis distribution:")
    print(df[diagnosis_column].value_counts(dropna=False))
else:
    print("\nDiagnosis column was not found.")

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Possible image mapping columns
print("\nPossible image mapping columns:")

for col in df.columns:
    if any(word in col.lower() for word in ["image", "file", "path", "scan"]):
        print(col)

print("\n===== INSPECTION COMPLETED =====")

