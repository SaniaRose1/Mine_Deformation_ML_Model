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
    "clean_insar_dataset.csv"
)

OUTPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "training_dataset.csv"
)

print("=" * 70)
print("CREATING FUTURE DEFORMATION TRAINING DATASET")
print("=" * 70)

# ============================================================
# STEP 1: READ ONLY TIMESTAMP + SPATIAL INFORMATION
# ============================================================

print("\nReading timestamps and pixel information...")

df_dates = pd.read_csv(
    INPUT_FILE,
    usecols=[
        "timestamp",
        "latitude",
        "longitude"
    ]
)

df_dates["timestamp"] = pd.to_datetime(
    df_dates["timestamp"]
)

# Sort by pixel and time
df_dates = df_dates.sort_values(
    ["latitude", "longitude", "timestamp"]
)

print("Rows:", len(df_dates))
print(
    "Dates:",
    df_dates["timestamp"].nunique()
)

# ============================================================
# STEP 2: CREATE FUTURE DEFORMATION TARGET
# ============================================================

print("\nCreating future deformation target...")

# For every pixel:
#
# current deformation
#        ↓
# future deformation
#
# Example:
#
# 2017-07-08 → 2017-07-20
# 2017-07-20 → 2017-08-13

df_dates["future_timestamp"] = (
    df_dates
    .groupby(
        ["latitude", "longitude"]
    )["timestamp"]
    .shift(-1)
)

# ============================================================
# STEP 3: READ DEFORMATION
# ============================================================

print("\nReading deformation values...")

deformation = pd.read_csv(
    INPUT_FILE,
    usecols=[
        "timestamp",
        "latitude",
        "longitude",
        "deformation"
    ]
)

deformation["timestamp"] = pd.to_datetime(
    deformation["timestamp"]
)

deformation = deformation.sort_values(
    ["latitude", "longitude", "timestamp"]
)

# ============================================================
# STEP 4: CREATE FUTURE DEFORMATION
# ============================================================

deformation["future_deformation"] = (
    deformation
    .groupby(
        ["latitude", "longitude"]
    )["deformation"]
    .shift(-1)
)

# Future date
deformation["future_timestamp"] = (
    deformation
    .groupby(
        ["latitude", "longitude"]
    )["timestamp"]
    .shift(-1)
)

# ============================================================
# STEP 5: ADD LAG FEATURES
# ============================================================

print("\nCreating deformation history features...")

group = deformation.groupby(
    ["latitude", "longitude"]
)["deformation"]

deformation["deformation_lag_1"] = group.shift(1)

deformation["deformation_lag_2"] = group.shift(2)

deformation["deformation_lag_3"] = group.shift(3)

# ============================================================
# STEP 6: READ WEATHER + MINE FEATURES
# ============================================================

print("\nReading weather and mine features...")

features = pd.read_csv(
    INPUT_FILE,
    usecols=[
        "timestamp",
        "latitude",
        "longitude",
        "temperature_C",
        "precipitation_mm",
        "distance_to_mine_km"
    ]
)

features["timestamp"] = pd.to_datetime(
    features["timestamp"]
)

# ============================================================
# STEP 7: MERGE
# ============================================================

print("\nCombining features...")

df = deformation.merge(
    features,
    on=[
        "timestamp",
        "latitude",
        "longitude"
    ],
    how="left"
)

# ============================================================
# STEP 8: TIME FEATURES
# ============================================================

print("\nCreating time features...")

df["year"] = df["timestamp"].dt.year

df["month"] = df["timestamp"].dt.month

df["day_of_year"] = (
    df["timestamp"].dt.dayofyear
)

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_year"] / 365
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_year"] / 365
)

# ============================================================
# STEP 9: WEATHER FEATURES
# ============================================================

df["precipitation_log"] = np.log1p(
    df["precipitation_mm"]
)

df["mine_proximity"] = (
    1 /
    (df["distance_to_mine_km"] + 0.1)
)

# ============================================================
# STEP 10: REMOVE ROWS WITHOUT FUTURE TARGET
# ============================================================

print("\nRemoving rows without future deformation...")

before = len(df)

df = df.dropna(
    subset=[
        "future_deformation"
    ]
)

print(
    "Rows removed:",
    before - len(df)
)

# ============================================================
# STEP 11: KEEP ONLY REQUIRED COLUMNS
# ============================================================

columns = [
    "timestamp",
    "future_timestamp",

    "latitude",
    "longitude",

    "deformation",
    "deformation_lag_1",
    "deformation_lag_2",
    "deformation_lag_3",

    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km",

    "year",
    "month",
    "day_of_year",

    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",

    "precipitation_log",
    "mine_proximity",

    "future_deformation"
]

df = df[columns]

# ============================================================
# STEP 12: REMOVE ROWS WITHOUT LAG HISTORY
# ============================================================

df = df.dropna(
    subset=[
        "deformation_lag_1",
        "deformation_lag_2",
        "deformation_lag_3"
    ]
)

# ============================================================
# STEP 13: SAVE
# ============================================================

print("\nSaving training dataset...")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# FINAL CHECK
# ============================================================

print("\n" + "=" * 70)
print("TRAINING DATASET CREATED")
print("=" * 70)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isna().sum())

print("\nTarget:")
print("future_deformation")

print("\nFirst 5 rows:")
print(
    df[
        [
            "timestamp",
            "future_timestamp",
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