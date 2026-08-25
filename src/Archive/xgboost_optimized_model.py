import pandas as pd
import numpy as np
import xgboost as xgb
import os
import gc

# ============================================================
# OPTIMIZED XGBOOST FUTURE DEFORMATION MODEL
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

TRAIN_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "train.csv"
)

TEST_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "test.csv"
)

MODEL_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "xgboost_optimized_deformation_model.json"
)

# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "latitude",
    "longitude",

    # Current deformation
    "deformation",

    # Temporal features
    "deformation_lag_1",
    "deformation_lag_2",
    "deformation_lag_3",
    "deformation_change",
    "deformation_rate",
    "rolling_mean_3",
    "rolling_std_3",

    # ERA5
    "temperature_C",
    "precipitation_mm",

    # Mine GIS
    "distance_to_mine_km",

    # ESP32 FEATURES
    "tilt_x",
    "tilt_y",
    "acceleration_magnitude",
    "vibration_rms",
    "displacement",
    "displacement_rate",
    "soil_moisture"
]

TARGET = "future_deformation"

# ============================================================
# SETTINGS
# ============================================================

TRAIN_SAMPLE_SIZE = 2_500_000
TEST_SAMPLE_SIZE = 1_000_000

RANDOM_STATE = 42

print("=" * 70)
print("OPTIMIZED XGBOOST FUTURE DEFORMATION MODEL")
print("=" * 70)

# ============================================================
# CHECK FEATURES
# ============================================================

print("\nChecking training dataset...")

header = pd.read_csv(
    TRAIN_FILE,
    nrows=5
)

missing_features = [
    f for f in FEATURES
    if f not in header.columns
]

if missing_features:
    print("\nERROR: Missing features:")
    for f in missing_features:
        print(" -", f)

    print("\nAvailable columns:")
    print(list(header.columns))

    raise SystemExit

if TARGET not in header.columns:
    raise SystemExit(
        f"Target '{TARGET}' not found."
    )

print("All required features found.")

# ============================================================
# LOAD TRAINING SAMPLE
# ============================================================

print("\nLoading training data...")

train_columns = FEATURES + [TARGET]

train = pd.read_csv(
    TRAIN_FILE,
    usecols=train_columns
)

print("Full training rows:", len(train))

# Sample if necessary
if len(train) > TRAIN_SAMPLE_SIZE:

    train = train.sample(
        n=TRAIN_SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

print("Training rows used:", len(train))

# ============================================================
# LOAD TEST SAMPLE
# ============================================================

print("\nLoading testing data...")

test = pd.read_csv(
    TEST_FILE,
    usecols=train_columns
)

print("Full testing rows:", len(test))

if len(test) > TEST_SAMPLE_SIZE:

    test = test.sample(
        n=TEST_SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

print("Testing rows used:", len(test))

# ============================================================
# HANDLE INVALID VALUES
# ============================================================

print("\nCleaning model data...")

train = train.replace(
    [np.inf, -np.inf],
    np.nan
)

test = test.replace(
    [np.inf, -np.inf],
    np.nan
)

before_train = len(train)
before_test = len(test)

train = train.dropna(
    subset=FEATURES + [TARGET]
)

test = test.dropna(
    subset=FEATURES + [TARGET]
)

print(
    "Training rows removed:",
    before_train - len(train)
)

print(
    "Testing rows removed:",
    before_test - len(test)
)

# ============================================================
# X / y
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("\nNumber of features:", len(FEATURES))

print("\nFeatures:")
for f in FEATURES:
    print(" -", f)

print("\nTarget:", TARGET)

# ============================================================
# XGBOOST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING OPTIMIZED XGBOOST")
print("=" * 70)

model = xgb.XGBRegressor(

    # Number of boosting rounds
    n_estimators=1000,

    # Smaller learning rate
    learning_rate=0.03,

    # Tree complexity
    max_depth=7,

    # Minimum samples/weight needed for split
    min_child_weight=5,

    # Row subsampling
    subsample=0.85,

    # Feature subsampling
    colsample_bytree=0.85,

    # Regularization
    reg_alpha=0.1,
    reg_lambda=3.0,

    # Objective
    objective="reg:squarederror",

    # Hardware
    tree_method="hist",

    # Reproducibility
    random_state=RANDOM_STATE,

    # Parallel processing
    n_jobs=-1,

    # Evaluation
    eval_metric="rmse",

    # Avoid unnecessary verbosity
    verbosity=1
)

print("\nStarting training...")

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

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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
print("OPTIMIZED MODEL RESULTS")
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
# EXTREME DEFORMATION PERFORMANCE
# ============================================================

# Lower 5% of actual future deformation
threshold = np.percentile(
    y_test.values,
    5
)

extreme_mask = (
    y_test.values <= threshold
)

if extreme_mask.sum() > 0:

    extreme_mae = mean_absolute_error(
        y_test.values[extreme_mask],
        predictions[extreme_mask]
    )

    extreme_rmse = np.sqrt(
        mean_squared_error(
            y_test.values[extreme_mask],
            predictions[extreme_mask]
        )
    )

    print("\nExtreme deformation threshold:")
    print(f"{threshold:.6f}")

    print(
        "Extreme-event MAE:",
        f"{extreme_mae:.6f}"
    )

    print(
        "Extreme-event RMSE:",
        f"{extreme_rmse:.6f}"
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
# SAVE MODEL
# ============================================================

model.save_model(
    MODEL_FILE
)

print("\n" + "=" * 70)
print("MODEL SAVED")
print("=" * 70)

print(MODEL_FILE)

# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = os.path.join(
    BASE,
    "dataset",
    "final",
    "optimized_predictions.csv"
)

prediction_output = pd.DataFrame({
    "actual_future_deformation": y_test.values,
    "predicted_future_deformation": predictions,
    "absolute_error": errors
})

prediction_output.to_csv(
    prediction_file,
    index=False
)

print("\nPredictions saved:")
print(prediction_file)

# ============================================================
# CLEAN MEMORY
# ============================================================

del train
del test
del X_train
del X_test
del y_train
del y_test

gc.collect()

print("\n" + "=" * 70)
print("OPTIMIZED XGBOOST COMPLETE")
print("=" * 70)