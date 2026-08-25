import xarray as xr
import numpy as np

file_path = r"D:\Users\shahi\Deformation\dataset\era5\data_stream-oper_stepType-accum.nc"

ds = xr.open_dataset(file_path)

print("\n========== DATASET ==========")
print(ds)

print("\n========== PRECIPITATION INFORMATION ==========")

tp = ds["tp"]

print("Variable:", tp.name)
print("Units:", tp.attrs.get("units"))
print("Long name:", tp.attrs.get("long_name"))
print("Shape:", tp.shape)

print("\n========== RAW PRECIPITATION VALUES ==========")

print("Minimum:", float(tp.min()))
print("Maximum:", float(tp.max()))
print("Mean:", float(tp.mean()))
print("Median:", float(tp.median()))

print("\nFirst 10 hourly values:")
print(tp.isel(latitude=0, longitude=0).values[:10])


# -------------------------------------------------
# Convert precipitation to daily values
# -------------------------------------------------

print("\n========== DAILY PRECIPITATION TEST ==========")

# Select one ERA5 grid point for inspection
point = tp.isel(latitude=0, longitude=0)

# Resample hourly precipitation to daily
daily_tp = point.resample(valid_time="1D").sum()

print("Number of daily values:", len(daily_tp))

print("\nFirst 10 daily precipitation values:")
print(daily_tp.values[:10])

print("\nDaily precipitation statistics:")
print("Minimum:", float(daily_tp.min()))
print("Maximum:", float(daily_tp.max()))
print("Mean:", float(daily_tp.mean()))
print("Median:", float(daily_tp.median()))

# -------------------------------------------------
# Check specific dates corresponding to InSAR dates
# -------------------------------------------------

print("\n========== INSAR DATE CHECK ==========")

dates = [
    "2017-07-08",
    "2017-07-20",
    "2017-08-13",
    "2017-09-06",
    "2017-09-30"
]

for date in dates:

    value = daily_tp.sel(
        valid_time=date,
        method="nearest"
    )

    print(date, "->", float(value.values), "m")


# -------------------------------------------------
# Check whether any daily values are missing
# -------------------------------------------------

print("\n========== MISSING VALUES ==========")

print(
    "Missing hourly values:",
    int(tp.isnull().sum())
)

print(
    "Missing daily values:",
    int(daily_tp.isnull().sum())
)


# -------------------------------------------------
# Check accumulated precipitation behavior
# -------------------------------------------------

print("\n========== PRECIPITATION METADATA ==========")

print("stepType:", tp.attrs.get("GRIB_stepType"))
print("stepUnits:", tp.attrs.get("GRIB_stepUnits"))
print("GRIB units:", tp.attrs.get("GRIB_units"))

ds.close()