import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# PATHS
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

FILE_PATH = os.path.join(
    BASE,
    "dataset",
    "final",
    "clean_insar_dataset.csv"
)

PLOT_DIR = os.path.join(
    BASE,
    "dataset",
    "final",
    "EDA_plots"
)

os.makedirs(PLOT_DIR, exist_ok=True)

# ============================================================
# SETTINGS
# ============================================================

SAMPLE_SIZE = 200_000
CHUNK_SIZE = 500_000

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# ============================================================
# LOAD SAMPLE
# ============================================================

print("\nLoading representative sample from entire dataset...")

rng = np.random.default_rng(42)

sample_parts = []

for chunk in pd.read_csv(
    FILE_PATH,
    chunksize=500_000
):
    n = min(2000, len(chunk))

    sample_parts.append(
        chunk.sample(
            n=n,
            random_state=int(rng.integers(0, 1_000_000))
        )
    )

sample = pd.concat(
    sample_parts,
    ignore_index=True
)


sample["timestamp"] = pd.to_datetime(
    sample["timestamp"]
)

print("Sample shape:", sample.shape)

print("\nSample timestamp range:")
print(sample["timestamp"].min())
print(sample["timestamp"].max())

print("\nNumber of sample dates:")
print(sample["timestamp"].nunique())

# ============================================================
# BASIC INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("1. BASIC INFORMATION")
print("=" * 70)

print("\nColumns:")
print(sample.columns.tolist())

print("\nData types:")
print(sample.dtypes)

print("\nMissing values:")
print(sample.isna().sum())

# ============================================================
# FULL DATASET STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("2. FULL DATASET STATISTICS")
print("=" * 70)

numeric_columns = [
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km"
]

count = 0

sum_values = {
    col: 0.0 for col in numeric_columns
}

sum_squared = {
    col: 0.0 for col in numeric_columns
}

minimum = {
    col: np.inf for col in numeric_columns
}

maximum = {
    col: -np.inf for col in numeric_columns
}

for chunk in pd.read_csv(
    FILE_PATH,
    chunksize=CHUNK_SIZE
):

    count += len(chunk)

    for col in numeric_columns:

        values = chunk[col].to_numpy()

        sum_values[col] += values.sum()

        sum_squared[col] += (
            np.square(values).sum()
        )

        minimum[col] = min(
            minimum[col],
            values.min()
        )

        maximum[col] = max(
            maximum[col],
            values.max()
        )

print("\nFull dataset rows:", count)

for col in numeric_columns:

    mean = sum_values[col] / count

    variance = (
        sum_squared[col] / count
        - mean ** 2
    )

    std = np.sqrt(
        max(variance, 0)
    )

    print("\n", col)

    print("Mean:", mean)
    print("Std:", std)
    print("Min:", minimum[col])
    print("Max:", maximum[col])

# ============================================================
# FUNCTION TO SAVE PLOTS
# ============================================================

def save_plot(filename):

    path = os.path.join(
        PLOT_DIR,
        filename
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", path)


# ============================================================
# 3. DEFORMATION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("3. DEFORMATION DISTRIBUTION")
print("=" * 70)

print(
    sample["deformation"].describe()
)

plt.figure(figsize=(10, 6))

plt.hist(
    sample["deformation"],
    bins=100
)

plt.xlabel("Deformation")
plt.ylabel("Frequency")
plt.title("Deformation Distribution")

save_plot(
    "01_deformation_distribution.png"
)

# ============================================================
# 4. TEMPERATURE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("4. TEMPERATURE DISTRIBUTION")
print("=" * 70)

print(
    sample["temperature_C"].describe()
)

plt.figure(figsize=(10, 6))

plt.hist(
    sample["temperature_C"],
    bins=50
)

plt.xlabel("Temperature (°C)")
plt.ylabel("Frequency")
plt.title("Temperature Distribution")

save_plot(
    "02_temperature_distribution.png"
)

# ============================================================
# 5. PRECIPITATION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("5. PRECIPITATION DISTRIBUTION")
print("=" * 70)

print(
    sample["precipitation_mm"].describe()
)

plt.figure(figsize=(10, 6))

plt.hist(
    sample["precipitation_mm"],
    bins=50
)

plt.xlabel("Precipitation (mm)")
plt.ylabel("Frequency")
plt.title("Precipitation Distribution")

save_plot(
    "03_precipitation_distribution.png"
)

# ============================================================
# 6. DISTANCE TO MINE
# ============================================================

print("\n" + "=" * 70)
print("6. DISTANCE TO MINE")
print("=" * 70)

print(
    sample["distance_to_mine_km"].describe()
)

plt.figure(figsize=(10, 6))

plt.hist(
    sample["distance_to_mine_km"],
    bins=50
)

plt.xlabel("Distance to Mine (km)")
plt.ylabel("Frequency")
plt.title("Distance to Nearest Mine")

save_plot(
    "04_distance_to_mine.png"
)

# ============================================================
# 7. SPATIAL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("7. SPATIAL DEFORMATION")
print("=" * 70)

plt.figure(figsize=(10, 8))

plt.scatter(
    sample["longitude"],
    sample["latitude"],
    c=sample["deformation"],
    s=2
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution of Deformation")

plt.colorbar(
    label="Deformation"
)

save_plot(
    "05_spatial_deformation.png"
)

# ============================================================
# 8. DEFORMATION VS TEMPERATURE
# ============================================================

print("\nCreating deformation vs temperature...")

plt.figure(figsize=(10, 6))

plt.scatter(
    sample["temperature_C"],
    sample["deformation"],
    s=2,
    alpha=0.3
)

plt.xlabel("Temperature (°C)")
plt.ylabel("Deformation")
plt.title("Deformation vs Temperature")

save_plot(
    "06_deformation_vs_temperature.png"
)

# ============================================================
# 9. DEFORMATION VS PRECIPITATION
# ============================================================

print("\nCreating deformation vs precipitation...")

plt.figure(figsize=(10, 6))

plt.scatter(
    sample["precipitation_mm"],
    sample["deformation"],
    s=2,
    alpha=0.3
)

plt.xlabel("Precipitation (mm)")
plt.ylabel("Deformation")
plt.title("Deformation vs Precipitation")

save_plot(
    "07_deformation_vs_precipitation.png"
)

# ============================================================
# 10. DEFORMATION VS MINE DISTANCE
# ============================================================

print("\nCreating deformation vs mine distance...")

plt.figure(figsize=(10, 6))

plt.scatter(
    sample["distance_to_mine_km"],
    sample["deformation"],
    s=2,
    alpha=0.3
)

plt.xlabel("Distance to Mine (km)")
plt.ylabel("Deformation")
plt.title("Deformation vs Distance to Mine")

save_plot(
    "08_deformation_vs_mine_distance.png"
)

# ============================================================
# 11. CORRELATION
# ============================================================

print("\n" + "=" * 70)
print("11. CORRELATION MATRIX")
print("=" * 70)

correlation_columns = [
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km"
]

corr = sample[
    correlation_columns
].corr()

print("\nCorrelation matrix:")
print(corr)

plt.figure(figsize=(10, 8))

plt.imshow(
    corr,
    interpolation="nearest"
)

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

plt.colorbar(
    label="Correlation"
)

plt.title("Feature Correlation Matrix")

save_plot(
    "09_correlation_matrix.png"
)

# ============================================================
# 12. TEMPORAL DEFORMATION
# ============================================================

print("\n" + "=" * 70)
print("12. TEMPORAL DEFORMATION")
print("=" * 70)

temporal = (
    sample
    .groupby("timestamp")["deformation"]
    .mean()
    .reset_index()
)

print("\nTemporal data:")
print(temporal.head())

plt.figure(figsize=(12, 6))

plt.plot(
    temporal["timestamp"],
    temporal["deformation"]
)

plt.xlabel("Date")
plt.ylabel("Mean Deformation")
plt.title("Mean Deformation Over Time")

plt.xticks(
    rotation=45
)

save_plot(
    "10_temporal_deformation.png"
)

# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETE")
print("=" * 70)

print("\nAll plots saved in:")

print(PLOT_DIR)

print("\nTotal plots created: 10")

print("=" * 70)