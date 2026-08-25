import pandas as pd
import os

file_path = r"D:\Users\shahi\Deformation\dataset\final\final_insar_era5_mine_dataset.csv"

print("=" * 60)
print("CHECKING FINAL DATASET")
print("=" * 60)

if not os.path.exists(file_path):
    print("ERROR: Final dataset not found!")
    exit()

df = pd.read_csv(file_path)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nTimestamp range:")
print(df["timestamp"].min(), "to", df["timestamp"].max())

print("\nUnique timestamps:")
print(df["timestamp"].nunique())

print("\nLatitude range:")
print(df["latitude"].min(), "to", df["latitude"].max())

print("\nLongitude range:")
print(df["longitude"].min(), "to", df["longitude"].max())

print("\nDeformation:")
print("Minimum:", df["deformation"].min())
print("Maximum:", df["deformation"].max())
print("Mean:", df["deformation"].mean())
print("Std:", df["deformation"].std())

print("\nTemperature:")
print("Minimum:", df["temperature_C"].min())
print("Maximum:", df["temperature_C"].max())

print("\nPrecipitation:")
print("Minimum:", df["precipitation_mm"].min())
print("Maximum:", df["precipitation_mm"].max())

print("\nDistance to mine:")
print("Minimum:", df["distance_to_mine_km"].min())
print("Maximum:", df["distance_to_mine_km"].max())

print("\nDistance to mining area:")
print("Minimum:", df["distance_to_mining_area_km"].min())
print("Maximum:", df["distance_to_mining_area_km"].max())

print("\n" + "=" * 60)
print("CHECK COMPLETE")
print("=" * 60)