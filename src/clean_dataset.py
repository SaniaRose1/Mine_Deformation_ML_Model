import pandas as pd
import numpy as np
import os

# ============================================================
# PATHS
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

INPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "final_insar_era5_mine_dataset.csv"
)

OUTPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "clean_insar_dataset.csv"
)

print("=" * 70)
print("CLEANING FINAL INSAR DATASET")
print("=" * 70)

# ============================================================
# LOAD
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(
    INPUT_FILE
)

print("Original shape:", df.shape)

# ============================================================
# TIMESTAMP
# ============================================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

# ============================================================
# REMOVE INVALID ROWS
# ============================================================

print("\nRemoving invalid rows...")

before = len(df)

df = df.dropna(
    subset=[
        "timestamp",
        "latitude",
        "longitude",
        "deformation",
        "temperature_C",
        "precipitation_mm",
        "distance_to_mine_km"
    ]
)

print(
    "Rows removed:",
    before - len(df)
)

# ============================================================
# REMOVE INFINITE VALUES
# ============================================================

numeric_columns = [
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km"
]

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=numeric_columns
)

# ============================================================
# PRECIPITATION VALIDATION
# ============================================================

df = df[
    df["precipitation_mm"] >= 0
]

# ============================================================
# REMOVE CONSTANT FEATURE
# ============================================================

print("\nRemoving constant features...")

if "distance_to_mining_area_km" in df.columns:

    unique_values = (
        df["distance_to_mining_area_km"]
        .nunique()
    )

    if unique_values <= 1:

        print(
            "Removing distance_to_mining_area_km "
            "because it has no variation."
        )

        df = df.drop(
            columns=[
                "distance_to_mining_area_km"
            ]
        )

# ============================================================
# REMOVE DUPLICATES
# ============================================================

print("\nRemoving duplicates...")

before = len(df)

df = df.drop_duplicates(
    subset=[
        "timestamp",
        "latitude",
        "longitude"
    ]
)

print(
    "Duplicate rows removed:",
    before - len(df)
)

# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    [
        "timestamp",
        "latitude",
        "longitude"
    ]
)

# ============================================================
# SAVE
# ============================================================

print("\nSaving cleaned dataset...")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CLEANING COMPLETE")
print("=" * 70)

print("Original rows:", before)
print("Final rows:", len(df))

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isna().sum())

print("\nFinal shape:")
print(df.shape)

print("\nSaved to:")
print(OUTPUT_FILE)

print("=" * 70)