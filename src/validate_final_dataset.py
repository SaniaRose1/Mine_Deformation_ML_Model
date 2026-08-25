import pandas as pd
import numpy as np

# ============================================================
# PATH
# ============================================================

file_path = (
    r"D:\Users\shahi\Deformation\dataset\final"
    r"\final_insar_era5_mine_dataset.csv"
)

print("=" * 70)
print("FINAL DATASET VALIDATION")
print("=" * 70)

# ============================================================
# LOAD
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(file_path)

print("Shape:", df.shape)

# ============================================================
# 1. TIMESTAMP VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("1. TIMESTAMP VALIDATION")
print("=" * 70)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

print("Invalid timestamps:", df["timestamp"].isna().sum())

print("Start date:", df["timestamp"].min())
print("End date:", df["timestamp"].max())

print(
    "Unique timestamps:",
    df["timestamp"].nunique()
)

print("\nObservations per timestamp:")

print(
    df.groupby("timestamp")
      .size()
      .describe()
)

# ============================================================
# 2. MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("2. MISSING VALUES")
print("=" * 70)

print(df.isnull().sum())

# ============================================================
# 3. DUPLICATES
# ============================================================

print("\n" + "=" * 70)
print("3. DUPLICATE VALIDATION")
print("=" * 70)

print(
    "Duplicate rows:",
    df.duplicated().sum()
)

print(
    "Duplicate pixel-date records:",
    df.duplicated(
        subset=[
            "timestamp",
            "latitude",
            "longitude"
        ]
    ).sum()
)

# ============================================================
# 4. UNIQUE PIXELS
# ============================================================

print("\n" + "=" * 70)
print("4. SPATIAL VALIDATION")
print("=" * 70)

unique_pixels = df[
    ["latitude", "longitude"]
].drop_duplicates()

print(
    "Unique spatial pixels:",
    len(unique_pixels)
)

print(
    "Latitude:",
    df["latitude"].min(),
    "to",
    df["latitude"].max()
)

print(
    "Longitude:",
    df["longitude"].min(),
    "to",
    df["longitude"].max()
)

# ============================================================
# 5. DEFORMATION VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("5. DEFORMATION VALIDATION")
print("=" * 70)

print(df["deformation"].describe())

print(
    "Infinite deformation values:",
    np.isinf(df["deformation"]).sum()
)

print(
    "Zero deformation:",
    (df["deformation"] == 0).sum()
)

# ============================================================
# 6. WEATHER VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("6. WEATHER VALIDATION")
print("=" * 70)

print("\nTemperature:")
print(df["temperature_C"].describe())

print(
    "Temperature range:",
    df["temperature_C"].min(),
    "to",
    df["temperature_C"].max()
)

print("\nPrecipitation:")
print(df["precipitation_mm"].describe())

print(
    "Precipitation range:",
    df["precipitation_mm"].min(),
    "to",
    df["precipitation_mm"].max()
)

print(
    "Negative precipitation:",
    (df["precipitation_mm"] < 0).sum()
)

# ============================================================
# 7. MINE DISTANCE VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("7. MINE DISTANCE VALIDATION")
print("=" * 70)

print("\nDistance to mine:")
print(
    df["distance_to_mine_km"].describe()
)

print(
    "Zero distance to mine:",
    (df["distance_to_mine_km"] == 0).sum()
)

print("\nDistance to mining area:")
print(
    df["distance_to_mining_area_km"].describe()
)

print(
    "Unique mining-area distances:",
    df["distance_to_mining_area_km"].nunique()
)

print(
    "Zero mining-area distance:",
    (df["distance_to_mining_area_km"] == 0).sum()
)

# ============================================================
# 8. FEATURE VARIANCE
# ============================================================

print("\n" + "=" * 70)
print("8. FEATURE VARIANCE")
print("=" * 70)

numeric_columns = [
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km",
    "distance_to_mining_area_km"
]

for column in numeric_columns:

    print(
        f"{column:30s}",
        "unique =",
        df[column].nunique(),
        "variance =",
        df[column].var()
    )

# ============================================================
# 9. CORRELATION
# ============================================================

print("\n" + "=" * 70)
print("9. CORRELATION WITH DEFORMATION")
print("=" * 70)

correlation_columns = [
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km",
    "distance_to_mining_area_km",
    "latitude",
    "longitude"
]

correlation = (
    df[correlation_columns]
    .corr()["deformation"]
    .sort_values(ascending=False)
)

print(correlation)

# ============================================================
# 10. CHECK TEMPORAL GAPS
# ============================================================

print("\n" + "=" * 70)
print("10. INSAR TIME INTERVALS")
print("=" * 70)

dates = (
    df["timestamp"]
    .drop_duplicates()
    .sort_values()
)

date_difference = dates.diff().dropna()

print(
    "Minimum interval:",
    date_difference.min()
)

print(
    "Maximum interval:",
    date_difference.max()
)

print(
    "Average interval:",
    date_difference.mean()
)

print("\nAll observation dates:")

print(
    dates.dt.strftime("%Y-%m-%d").to_list()
)

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION COMPLETE")
print("=" * 70)
