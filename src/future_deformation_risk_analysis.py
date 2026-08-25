import pandas as pd
import numpy as np
import os

# ============================================================
# FUTURE DEFORMATION + RISK ANALYSIS
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

PREDICTION_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "temporal_predictions.csv"
)

OUTPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "risk_analysis.csv"
)

SUMMARY_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "risk_summary.txt"
)

print("=" * 70)
print("FUTURE DEFORMATION RISK ANALYSIS")
print("=" * 70)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print("\nLoading model predictions...")

df = pd.read_csv(PREDICTION_FILE)

print("Rows loaded:", len(df))

print("\nColumns:")
print(list(df.columns))


# ============================================================
# CHECK REQUIRED COLUMN
# ============================================================

if "predicted_future_deformation" not in df.columns:
    raise ValueError(
        "predicted_future_deformation column not found."
    )


# ============================================================
# RISK FUNCTION
# ============================================================

def classify_risk(deformation):

    # More negative deformation = greater subsidence risk

    if deformation <= -0.10:
        return "CRITICAL"

    elif deformation <= -0.05:
        return "HIGH"

    elif deformation <= -0.02:
        return "MODERATE"

    else:
        return "LOW"


# ============================================================
# CREATE RISK
# ============================================================

print("\nCreating risk levels...")

df["risk_level"] = (
    df["predicted_future_deformation"]
    .apply(classify_risk)
)


# ============================================================
# RISK SCORE
# ============================================================

def risk_score(risk):

    if risk == "LOW":
        return 1

    elif risk == "MODERATE":
        return 2

    elif risk == "HIGH":
        return 3

    elif risk == "CRITICAL":
        return 4

    return 0


df["risk_score"] = (
    df["risk_level"]
    .apply(risk_score)
)


# ============================================================
# RECOMMENDATION
# ============================================================

def recommendation(risk):

    if risk == "LOW":
        return "Normal monitoring."

    elif risk == "MODERATE":
        return (
            "Increase monitoring frequency "
            "and inspect the affected area."
        )

    elif risk == "HIGH":
        return (
            "Immediate field inspection recommended "
            "and increase sensor monitoring."
        )

    elif risk == "CRITICAL":
        return (
            "Critical subsidence risk. "
            "Issue warning and perform immediate safety assessment."
        )

    return "Unknown"


df["recommendation"] = (
    df["risk_level"]
    .apply(recommendation)
)


# ============================================================
# ERROR INFORMATION
# ============================================================

if "actual_future_deformation" in df.columns:

    df["prediction_error"] = (
        df["actual_future_deformation"]
        - df["predicted_future_deformation"]
    )

    df["absolute_error"] = (
        df["prediction_error"].abs()
    )


# ============================================================
# DISPLAY SAMPLE
# ============================================================

print("\n" + "=" * 70)
print("RISK ANALYSIS EXAMPLES")
print("=" * 70)

print(
    df[
        [
            "predicted_future_deformation",
            "risk_level",
            "risk_score",
            "recommendation"
        ]
    ].head(20).to_string(index=False)
)


# ============================================================
# RISK DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("RISK DISTRIBUTION")
print("=" * 70)

risk_counts = (
    df["risk_level"]
    .value_counts()
)

print(risk_counts)


# ============================================================
# RISK PERCENTAGES
# ============================================================

risk_percentages = (
    df["risk_level"]
    .value_counts(normalize=True)
    * 100
)

print("\nRisk percentages:")

for risk in [
    "LOW",
    "MODERATE",
    "HIGH",
    "CRITICAL"
]:

    percentage = risk_percentages.get(
        risk,
        0
    )

    print(
        f"{risk:10s}: "
        f"{percentage:.2f}%"
    )


# ============================================================
# MOST DANGEROUS PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("10 MOST DANGEROUS PREDICTIONS")
print("=" * 70)

dangerous = (
    df.sort_values(
        "predicted_future_deformation"
    )
    .head(10)
)

print(
    dangerous[
        [
            "predicted_future_deformation",
            "risk_level",
            "risk_score",
            "recommendation"
        ]
    ].to_string(index=False)
)


# ============================================================
# DEFORMATION STATISTICS
# ============================================================

predicted = df[
    "predicted_future_deformation"
]

print("\n" + "=" * 70)
print("PREDICTED DEFORMATION STATISTICS")
print("=" * 70)

print(
    f"Mean      : {predicted.mean():.6f}"
)

print(
    f"Std       : {predicted.std():.6f}"
)

print(
    f"Minimum   : {predicted.min():.6f}"
)

print(
    f"Maximum   : {predicted.max():.6f}"
)

print(
    f"Median    : {predicted.median():.6f}"
)


# ============================================================
# SAVE COMPLETE RISK DATASET
# ============================================================

print("\nSaving risk analysis...")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "Risk analysis saved:"
)

print(OUTPUT_FILE)


# ============================================================
# SAVE SUMMARY
# ============================================================

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "FUTURE DEFORMATION RISK ANALYSIS\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(
        f"Total predictions: {len(df)}\n\n"
    )

    f.write(
        "RISK DISTRIBUTION\n"
    )

    f.write("-" * 60 + "\n")

    for risk in [
        "LOW",
        "MODERATE",
        "HIGH",
        "CRITICAL"
    ]:

        count = risk_counts.get(
            risk,
            0
        )

        percentage = risk_percentages.get(
            risk,
            0
        )

        f.write(
            f"{risk}: "
            f"{count} "
            f"({percentage:.2f}%)\n"
        )

    f.write("\n")

    f.write(
        "RISK THRESHOLDS\n"
    )

    f.write("-" * 60 + "\n")

    f.write(
        "LOW      : deformation > -0.02\n"
    )

    f.write(
        "MODERATE : -0.05 to -0.02\n"
    )

    f.write(
        "HIGH     : -0.10 to -0.05\n"
    )

    f.write(
        "CRITICAL : <= -0.10\n"
    )

    f.write("\n")

    f.write(
        "PREDICTED DEFORMATION STATISTICS\n"
    )

    f.write("-" * 60 + "\n")

    f.write(
        f"Mean   : {predicted.mean():.6f}\n"
    )

    f.write(
        f"Std    : {predicted.std():.6f}\n"
    )

    f.write(
        f"Minimum: {predicted.min():.6f}\n"
    )

    f.write(
        f"Maximum: {predicted.max():.6f}\n"
    )

print(
    "\nSummary saved:"
)

print(SUMMARY_FILE)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("RISK ANALYSIS COMPLETE")
print("=" * 70)