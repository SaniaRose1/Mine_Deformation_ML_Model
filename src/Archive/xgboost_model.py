import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# ============================================================
# XGBOOST - FUTURE DEFORMATION PREDICTION
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

TRAIN_FILE = os.path.join(
    BASE, "dataset", "final", "train.csv"
)

TEST_FILE = os.path.join(
    BASE, "dataset", "final", "test.csv"
)

print("=" * 70)
print("XGBOOST FUTURE DEFORMATION PREDICTION")
print("=" * 70)

# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km",
    "deformation_lag_1"
]

TARGET = "future_deformation"

# ============================================================
# LOAD TRAINING SAMPLE
# ============================================================

print("\nLoading training sample...")

train = pd.read_csv(
    TRAIN_FILE,
    usecols=FEATURES + [TARGET]
)

# Use a representative sample to avoid excessive RAM usage
MAX_TRAIN = 2_000_000

if len(train) > MAX_TRAIN:
    train = train.sample(
        n=MAX_TRAIN,
        random_state=42
    )

print("Training rows used:", len(train))

# ============================================================
# LOAD TEST SAMPLE
# ============================================================

print("\nLoading test sample...")

test = pd.read_csv(
    TEST_FILE,
    usecols=FEATURES + [TARGET]
)

MAX_TEST = 1_000_000

if len(test) > MAX_TEST:
    test = test.sample(
        n=MAX_TEST,
        random_state=42
    )

print("Testing rows used:", len(test))

# ============================================================
# X / Y
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("\nFeatures:")
print(FEATURES)

print("\nTarget:")
print(TARGET)

# ============================================================
# XGBOOST MODEL
# ============================================================

print("\nTraining XGBoost...")

model = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

print("Training complete.")

# ============================================================
# PREDICTION
# ============================================================

print("\nMaking predictions...")

predictions = model.predict(X_test)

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
print("MODEL RESULTS")
print("=" * 70)

print(f"\nMAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R²   : {r2:.6f}")

# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print("\nFirst 10 predictions:")

for actual, predicted in zip(
    y_test.iloc[:10],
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

print(importance.to_string(index=False))

# ============================================================
# SAVE MODEL
# ============================================================

MODEL_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "xgboost_deformation_model.json"
)

model.save_model(MODEL_FILE)

print("\nModel saved to:")
print(MODEL_FILE)

print("\n" + "=" * 70)
print("XGBOOST COMPLETE")
print("=" * 70)