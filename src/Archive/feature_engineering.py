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
    "feature_engineered_dataset.csv"
)

print("=" * 70)
print("MEMORY-EFFICIENT FEATURE ENGINEERING")
print("=" * 70)

# ============================================================
# IMPORTANT
# ============================================================

# We process one timestamp at a time.
# Your dataset contains 127 timestamps and 394,924 pixels/timestamp.

FEATURE_COLUMNS = [
    "timestamp",
    "latitude",
    "longitude",
    "deformation",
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
    "deformation_lag_1",
    "deformation_lag_2",
    "deformation_lag_3",
    "deformation_change",
    "deformation_change_2",
    "temperature_change",
    "precipitation_log",
    "mine_proximity"
]

# ============================================================
# GET UNIQUE DATES
# ============================================================

print("\nReading timestamps...")

dates = pd.read_csv(
    INPUT_FILE,
    usecols=["timestamp"]
)["timestamp"].unique()

dates = sorted(dates)

print("Number of timestamps:", len(dates))
print("First:", dates[0])
print("Last:", dates[-1])

# ============================================================
# CREATE OUTPUT
# ============================================================

if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)

first_write = True

# Store previous observations for lag calculation
previous = {}

# ============================================================
# PROCESS ONE DATE AT A TIME
# ============================================================

for i, date in enumerate(dates):

    print(
        f"\nProcessing {i + 1}/{len(dates)}: {date}"
    )

    df = pd.read_csv(
        INPUT_FILE,
        usecols=[
            "timestamp",
            "latitude",
            "longitude",
            "deformation",
            "temperature_C",
            "precipitation_mm",
            "distance_to_mine_km"
        ]
    )

    # Keep only current date
    df = df[
        df["timestamp"] == date
    ].copy()

    if len(df) == 0:
        continue

    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    dt = pd.to_datetime(
        df["timestamp"]
    )

    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day_of_year"] = dt.dt.dayofyear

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

    # --------------------------------------------------------
    # PIXEL KEY
    # --------------------------------------------------------

    keys = list(
        zip(
            df["latitude"].round(6),
            df["longitude"].round(6)
        )
    )

    # --------------------------------------------------------
    # LAG FEATURES
    # --------------------------------------------------------

    lag1 = []
    lag2 = []
    lag3 = []

    for key in keys:

        history = previous.get(
            key,
            []
        )

        lag1.append(
            history[-1]
            if len(history) >= 1
            else np.nan
        )

        lag2.append(
            history[-2]
            if len(history) >= 2
            else np.nan
        )

        lag3.append(
            history[-3]
            if len(history) >= 3
            else np.nan
        )

    df["deformation_lag_1"] = lag1
    df["deformation_lag_2"] = lag2
    df["deformation_lag_3"] = lag3

    # --------------------------------------------------------
    # DEFORMATION CHANGE
    # --------------------------------------------------------

    df["deformation_change"] = (
        df["deformation"]
        - df["deformation_lag_1"]
    )

    df["deformation_change_2"] = (
        df["deformation"]
        - df["deformation_lag_2"]
    )

    # --------------------------------------------------------
    # WEATHER FEATURES
    # --------------------------------------------------------

    df["temperature_change"] = np.nan

    df["precipitation_log"] = np.log1p(
        df["precipitation_mm"]
    )

    # --------------------------------------------------------
    # MINE PROXIMITY
    # --------------------------------------------------------

    df["mine_proximity"] = (
        1.0 /
        (df["distance_to_mine_km"] + 0.1)
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        mode="a",
        header=first_write,
        index=False
    )

    first_write = False

    # --------------------------------------------------------
    # UPDATE HISTORY
    # --------------------------------------------------------

    for key, value in zip(
        keys,
        df["deformation"].values
    ):

        history = previous.get(
            key,
            []
        )

        history.append(value)

        if len(history) > 3:
            history = history[-3:]

        previous[key] = history

    # Free memory
    del df

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 70)

print("\nSaved to:")
print(OUTPUT_FILE)

print("=" * 70)