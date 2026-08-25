import pandas as pd
import numpy as np
import xgboost as xgb
import os
import gc

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# FAST TEMPORAL-FEATURE XGBOOST
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

TRAIN_FILE = os.path.join(
    BASE, "dataset", "final", "train.csv"
)

TEST_FILE = os.path.join(
    BASE, "dataset", "final", "test.csv"
)

MODEL_FILE = os.path.join(
    BASE, "dataset", "final",
    "xgboost_temporal_deformation_model.json"
)

# Number of rows used for training/testing
TRAIN_SAMPLE = 2_000_000
TEST_SAMPLE = 1_000_000

RANDOM_STATE = 42

print("=" * 70)
print("FAST TEMPORAL-FEATURE XGBOOST")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading training data...")

columns = [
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

train = pd.read_csv(
    TRAIN_FILE,
    usecols=columns
)

test = pd.read_csv(
    TEST_FILE,
    usecols=columns
)

print("Full training rows:", len(train))
print("Full testing rows :", len(test))


# ============================================================
# SAMPLE
# ============================================================

if len(train) > TRAIN_SAMPLE:
    train = train.sample(
        TRAIN_SAMPLE,
        random_state=RANDOM_STATE
    )

if len(test) > TEST_SAMPLE:
    test = test.sample(
        TEST_SAMPLE,
        random_state=RANDOM_STATE
    )

print("\nTraining rows used:", len(train))
print("Testing rows used :", len(test))


# ============================================================
# TEMPORAL FEATURE FUNCTION
# ============================================================

def create_temporal_features(df):

    df = df.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    # Sort by pixel and time
    df = df.sort_values(
        ["latitude", "longitude", "timestamp"]
    )

    group = df.groupby(
        ["latitude", "longitude"],
        sort=False
    )

    # --------------------------------------------------------
    # LAG 2
    # --------------------------------------------------------

    df["deformation_lag_2"] = (
        group["deformation"].shift(2)
    )

    # --------------------------------------------------------
    # LAG 3
    # --------------------------------------------------------

    df["deformation_lag_3"] = (
        group["deformation"].shift(3)
    )

    # --------------------------------------------------------
    # DEFORMATION CHANGE
    # --------------------------------------------------------

    df["deformation_change"] = (
        df["deformation"]
        - df["deformation_lag_1"]
    )

    # --------------------------------------------------------
    # TIME DIFFERENCE
    # --------------------------------------------------------

    previous_timestamp = (
        group["timestamp"].shift(1)
    )

    days = (
        df["timestamp"] - previous_timestamp
    ).dt.total_seconds() / 86400.0

    days = days.replace(
        0,
        np.nan
    )

    # --------------------------------------------------------
    # DEFORMATION RATE
    # --------------------------------------------------------

    df["deformation_rate"] = (
        df["deformation_change"] / days
    )

    # --------------------------------------------------------
    # ROLLING MEAN
    # --------------------------------------------------------

    df["rolling_mean_3"] = (
        group["deformation"]
        .transform(
            lambda x:
            x.rolling(
                3,
                min_periods=2
            ).mean()
        )
    )

    # --------------------------------------------------------
    # ROLLING STD
    # --------------------------------------------------------

    df["rolling_std_3"] = (
        group["deformation"]
        .transform(
            lambda x:
            x.rolling(
                3,
                min_periods=2
            ).std()
        )
    )

    return df


# ============================================================
# CREATE FEATURES
# ============================================================

print("\nCreating temporal features for training...")

train = create_temporal_features(train)

print("Training temporal features complete.")

print("\nCreating temporal features for testing...")

test = create_temporal_features(test)

print("Testing temporal features complete.")


# ============================================================
# FEATURE LIST
# ============================================================

FEATURES = [
    "latitude",
    "longitude",

    "deformation",
    "deformation_lag_1",
    "deformation_lag_2",
    "deformation_lag_3",

    "deformation_change",
    "deformation_rate",

    "rolling_mean_3",
    "rolling_std_3",

    "temperature_C",
    "precipitation_mm",

    "distance_to_mine_km"
]

TARGET = "future_deformation"


# ============================================================
# CLEAN
# ============================================================

print("\nCleaning temporal features...")

train = train.replace(
    [np.inf, -np.inf],
    np.nan
)

test = test.replace(
    [np.inf, -np.inf],
    np.nan
)

train = train.dropna(
    subset=FEATURES + [TARGET]
)

test = test.dropna(
    subset=FEATURES + [TARGET]
)

print("Training rows after cleaning:", len(train))
print("Testing rows after cleaning :", len(test))


# ============================================================
# X / Y
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# XGBOOST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING XGBOOST")
print("=" * 70)

model = xgb.XGBRegressor(

    n_estimators=1000,

    learning_rate=0.03,

    max_depth=7,

    min_child_weight=5,

    subsample=0.85,

    colsample_bytree=0.85,

    reg_alpha=0.1,

    reg_lambda=3.0,

    objective="reg:squarederror",

    tree_method="hist",

    n_jobs=-1,

    random_state=RANDOM_STATE,

    eval_metric="rmse",

    early_stopping_rounds=50
)


model.fit(
    X_train,
    y_train,

    eval_set=[
        (X_test, y_test)
    ],

    verbose=50
)


print("\nTraining complete.")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    X_test
)


# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n" + "=" * 70)
print("TEMPORAL XGBOOST RESULTS")
print("=" * 70)

print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R²   : {r2:.6f}")


# ============================================================
# ERROR ANALYSIS
# ============================================================

errors = np.abs(
    y_test.values - predictions
)

print("\n" + "=" * 70)
print("ERROR ANALYSIS")
print("=" * 70)

print(
    f"Within ±0.01: "
    f"{np.mean(errors <= 0.01) * 100:.2f}%"
)

print(
    f"Within ±0.02: "
    f"{np.mean(errors <= 0.02) * 100:.2f}%"
)

print(
    f"Maximum absolute error: "
    f"{errors.max():.6f}"
)


# ============================================================
# EXTREME DEFORMATION
# ============================================================

threshold = np.percentile(
    y_test.values,
    5
)

mask = (
    y_test.values <= threshold
)

if mask.sum() > 0:

    extreme_mae = mean_absolute_error(
        y_test.values[mask],
        predictions[mask]
    )

    extreme_rmse = np.sqrt(
        mean_squared_error(
            y_test.values[mask],
            predictions[mask]
        )
    )

    print("\nExtreme deformation threshold:")
    print(f"{threshold:.6f}")

    print(
        f"Extreme MAE : {extreme_mae:.6f}"
    )

    print(
        f"Extreme RMSE: {extreme_rmse:.6f}"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

print(
    importance.to_string(
        index=False
    )
)


# ============================================================
# FIRST 10 PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 10 PREDICTIONS")
print("=" * 70)

for actual, predicted in zip(
    y_test.values[:10],
    predictions[:10]
):

    print(
        f"Actual: {actual:.6f} | "
        f"Predicted: {predicted:.6f}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

model.save_model(
    MODEL_FILE
)

print("\nModel saved:")
print(MODEL_FILE)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = os.path.join(
    BASE,
    "dataset",
    "final",
    "temporal_predictions.csv"
)

pd.DataFrame({
    "actual_future_deformation":
        y_test.values,

    "predicted_future_deformation":
        predictions,

    "absolute_error":
        errors
}).to_csv(
    prediction_file,
    index=False
)

print("\nPredictions saved:")
print(prediction_file)


# ============================================================
# COMPLETE
# ============================================================

del train
del test
del X_train
del X_test
del y_train
del y_test

gc.collect()

print("\n" + "=" * 70)
print("TEMPORAL XGBOOST COMPLETE")
print("=" * 70)