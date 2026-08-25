import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# XGBOOST MODEL VALIDATION
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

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
    "xgboost_deformation_model.json"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "dataset",
    "final",
    "model_validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("XGBOOST MODEL VALIDATION")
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
# LOAD TEST SAMPLE
# ============================================================

print("\nLoading 1,000,000 test rows...")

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

print("Validation rows:", len(test))

# ============================================================
# X / Y
# ============================================================

X_test = test[FEATURES]
y_test = test[TARGET]

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained XGBoost model...")

model = xgb.XGBRegressor()

model.load_model(MODEL_FILE)

print("Model loaded successfully.")

# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(X_test)

# ============================================================
# RESIDUALS
# ============================================================

residuals = y_test.values - predictions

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

# ============================================================
# ADD PREDICTIONS TO DATAFRAME
# ============================================================

results = test.copy()

results["predicted_deformation"] = predictions

results["residual"] = residuals

results["absolute_error"] = np.abs(
    residuals
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)

print(f"\nMAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R²   : {r2:.6f}")

print("\nInterpretation:")

if r2 >= 0.90:
    print("Excellent predictive performance.")
elif r2 >= 0.75:
    print("Good predictive performance.")
elif r2 >= 0.50:
    print("Moderate predictive performance.")
else:
    print("Weak predictive performance.")

# ============================================================
# ERROR STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("ERROR STATISTICS")
print("=" * 70)

print(f"\nMean residual: {residuals.mean():.6f}")
print(f"Std residual : {residuals.std():.6f}")
print(f"Max absolute error: {np.abs(residuals).max():.6f}")

print(
    f"\nWithin ±0.01 deformation: "
    f"{(np.abs(residuals) <= 0.01).mean() * 100:.2f}%"
)

print(
    f"Within ±0.02 deformation: "
    f"{(np.abs(residuals) <= 0.02).mean() * 100:.2f}%"
)

# ============================================================
# WORST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("10 WORST PREDICTIONS")
print("=" * 70)

worst = results.sort_values(
    "absolute_error",
    ascending=False
).head(10)

print(
    worst[
        [
            "deformation",
            "future_deformation",
            "predicted_deformation",
            "absolute_error"
        ]
    ].to_string(index=False)
)

# ============================================================
# PLOT 1: ACTUAL VS PREDICTED
# ============================================================

print("\nCreating Actual vs Predicted plot...")

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    s=5,
    alpha=0.3
)

minimum = min(
    y_test.min(),
    predictions.min()
)

maximum = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Future Deformation")
plt.ylabel("Predicted Future Deformation")
plt.title("Actual vs Predicted Future Deformation")

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "01_actual_vs_predicted.png"
)

plt.savefig(path, dpi=150)
plt.close()

print("Saved:", path)

# ============================================================
# PLOT 2: RESIDUALS
# ============================================================

print("Creating residual plot...")

plt.figure(figsize=(8, 6))

plt.scatter(
    predictions,
    residuals,
    s=5,
    alpha=0.3
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel("Predicted Future Deformation")
plt.ylabel("Residual")
plt.title("Residuals vs Predicted Deformation")

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "02_residuals.png"
)

plt.savefig(path, dpi=150)
plt.close()

print("Saved:", path)

# ============================================================
# PLOT 3: RESIDUAL DISTRIBUTION
# ============================================================

print("Creating residual distribution...")

plt.figure(figsize=(8, 6))

plt.hist(
    residuals,
    bins=100
)

plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.title("Residual Distribution")

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "03_residual_distribution.png"
)

plt.savefig(path, dpi=150)
plt.close()

print("Saved:", path)

# ============================================================
# PLOT 4: FEATURE IMPORTANCE
# ============================================================

print("Creating feature importance plot...")

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=True
)

plt.figure(figsize=(8, 6))

plt.barh(
    importance["feature"],
    importance["importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("XGBoost Feature Importance")

plt.tight_layout()

path = os.path.join(
    OUTPUT_DIR,
    "04_feature_importance.png"
)

plt.savefig(path, dpi=150)
plt.close()

print("Saved:", path)

# ============================================================
# SAVE VALIDATION PREDICTIONS
# ============================================================

RESULT_FILE = os.path.join(
    OUTPUT_DIR,
    "validation_predictions.csv"
)

results.to_csv(
    RESULT_FILE,
    index=False
)

# ============================================================
# SAVE METRICS
# ============================================================

METRICS_FILE = os.path.join(
    OUTPUT_DIR,
    "validation_metrics.txt"
)

with open(METRICS_FILE, "w") as f:

    f.write("XGBOOST MODEL VALIDATION\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Validation rows: {len(test)}\n")
    f.write(f"MAE: {mae:.6f}\n")
    f.write(f"RMSE: {rmse:.6f}\n")
    f.write(f"R2: {r2:.6f}\n")

    f.write(
        f"Mean residual: {residuals.mean():.6f}\n"
    )

    f.write(
        f"Residual std: {residuals.std():.6f}\n"
    )

# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("MODEL VALIDATION COMPLETE")
print("=" * 70)

print("\nValidation folder:")
print(OUTPUT_DIR)

print("\nFiles created:")
print("01_actual_vs_predicted.png")
print("02_residuals.png")
print("03_residual_distribution.png")
print("04_feature_importance.png")
print("validation_predictions.csv")
print("validation_metrics.txt")

print("\n" + "=" * 70)