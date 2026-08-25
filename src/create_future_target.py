import pandas as pd
import os

# ============================================================
# FAST FUTURE DEFORMATION TARGET CREATION
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

INPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "clean_insar_dataset.csv"
)

OUTPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "training_dataset.csv"
)

print("=" * 70)
print("FAST FUTURE TARGET CREATION")
print("=" * 70)

# ------------------------------------------------------------
# READ ONLY REQUIRED COLUMNS
# ------------------------------------------------------------

print("\nLoading required columns...")

columns = [
    "timestamp",
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km"
]

df = pd.read_csv(
    INPUT_FILE,
    usecols=columns
)

print("Loaded rows:", len(df))

# ------------------------------------------------------------
# TIMESTAMP
# ------------------------------------------------------------

df["timestamp"] = pd.to_datetime(df["timestamp"])

# ------------------------------------------------------------
# SORT BY PIXEL + TIME
# ------------------------------------------------------------

print("\nSorting by pixel and timestamp...")

df.sort_values(
    ["latitude", "longitude", "timestamp"],
    inplace=True
)

# ------------------------------------------------------------
# CREATE FUTURE DEFORMATION
# ------------------------------------------------------------

print("\nCreating future deformation...")

df["future_deformation"] = (
    df.groupby(
        ["latitude", "longitude"],
        sort=False
    )["deformation"]
    .shift(-1)
)

# ------------------------------------------------------------
# CREATE PREVIOUS DEFORMATION
# ------------------------------------------------------------

print("Creating previous deformation...")

df["deformation_lag_1"] = (
    df.groupby(
        ["latitude", "longitude"],
        sort=False
    )["deformation"]
    .shift(1)
)

# ------------------------------------------------------------
# REMOVE ONLY INVALID TARGET/HISTORY ROWS
# ------------------------------------------------------------

print("\nRemoving rows without target/history...")

df = df[
    df["future_deformation"].notna()
    &
    df["deformation_lag_1"].notna()
]

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

print("\nSaving training dataset...")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ------------------------------------------------------------
# CHECK
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING DATASET CREATED")
print("=" * 70)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isna().sum())

print("\nTarget:")
print("future_deformation")

print("\nExample:")
print(
    df[
        [
            "timestamp",
            "latitude",
            "longitude",
            "deformation",
            "deformation_lag_1",
            "temperature_C",
            "precipitation_mm",
            "distance_to_mine_km",
            "future_deformation"
        ]
    ].head()
)

print("\nSaved to:")
print(OUTPUT_FILE)

print("=" * 70)