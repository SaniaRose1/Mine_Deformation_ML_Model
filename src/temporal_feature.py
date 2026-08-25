import pandas as pd
import numpy as np
import os

# ============================================================
# TEMPORAL FEATURE ENGINEERING
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

INPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "training_dataset.csv"
)

OUTPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "training_dataset_features.csv"
)

print("=" * 70)
print("TEMPORAL FEATURE ENGINEERING")
print("=" * 70)

# ------------------------------------------------------------
# IMPORTANT:
# Your dataset contains many pixels observed over time.
# We process each pixel separately.
# ------------------------------------------------------------

FEATURES = [
    "timestamp",
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km",
    "future_deformation",
    "deformation_lag_1"
]

CHUNK_SIZE = 500_000

# Remove old file
if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)

first_chunk = True

# ============================================================
# LOAD DATA
# ============================================================

print("\nReading dataset in chunks...")

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        usecols=FEATURES,
        chunksize=CHUNK_SIZE
    ),
    start=1
):

    print(
        f"Processing chunk {chunk_number} "
        f"| Rows: {len(chunk)}"
    )

    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    chunk["timestamp"] = pd.to_datetime(
        chunk["timestamp"]
    )

    # --------------------------------------------------------
    # Sort within chunk
    # --------------------------------------------------------

    chunk = chunk.sort_values(
        ["latitude", "longitude", "timestamp"]
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # These features are calculated using available
    # previous observations.
    # --------------------------------------------------------

    group = chunk.groupby(
        ["latitude", "longitude"],
        sort=False
    )

    # Lag 2
    chunk["deformation_lag_2"] = group[
        "deformation"
    ].shift(2)

    # Lag 3
    chunk["deformation_lag_3"] = group[
        "deformation"
    ].shift(3)

    # Change from previous observation
    chunk["deformation_change"] = (
        chunk["deformation"]
        - chunk["deformation_lag_1"]
    )

    # --------------------------------------------------------
    # Time difference in days
    # --------------------------------------------------------

    previous_time = group["timestamp"].shift(1)

    time_difference = (
        chunk["timestamp"] - previous_time
    ).dt.total_seconds() / 86400.0

    # Avoid division by zero
    time_difference = time_difference.replace(
        0,
        np.nan
    )

    # Deformation rate
    chunk["deformation_rate"] = (
        chunk["deformation_change"]
        / time_difference
    )

    # --------------------------------------------------------
    # Rolling features
    # --------------------------------------------------------

    chunk["rolling_mean_3"] = (
        group["deformation"]
        .transform(
            lambda x:
            x.rolling(
                window=3,
                min_periods=2
            ).mean()
        )
    )

    chunk["rolling_std_3"] = (
        group["deformation"]
        .transform(
            lambda x:
            x.rolling(
                window=3,
                min_periods=2
            ).std()
        )
    )

    # --------------------------------------------------------
    # Replace infinite values
    # --------------------------------------------------------

    chunk = chunk.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    chunk.to_csv(
        OUTPUT_FILE,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 70)

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nNew features:")
print("deformation_lag_2")
print("deformation_lag_3")
print("deformation_change")
print("deformation_rate")
print("rolling_mean_3")
print("rolling_std_3")

print("=" * 70)