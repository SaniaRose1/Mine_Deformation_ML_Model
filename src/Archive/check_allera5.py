import xarray as xr
import os

era5_dir = r"D:\Users\shahi\Deformation\dataset\era5"

files = [
    "temperature_2017.nc",
    "precipitation_2017.nc",
    "temperature_2018.nc",
    "precipitation_2018.nc",
    "temperature_2019.nc",
    "precipitation_2019.nc",
    "temperature_2020.nc",
    "precipitation_2020.nc",
    "temperature_2021.nc",
    "precipitation_2021.nc",
]

print("\n========== ERA5 FILE CHECK ==========\n")

for filename in files:

    path = os.path.join(era5_dir, filename)

    print("--------------------------------------")
    print(filename)

    if not os.path.exists(path):
        print("ERROR: File not found!")
        continue

    ds = xr.open_dataset(path)

    print("Variables:", list(ds.data_vars))
    print("Dimensions:", dict(ds.sizes))

    if "valid_time" in ds:
        times = ds["valid_time"]

        print("Start:", times.values[0])
        print("End:", times.values[-1])
        print("Number of time points:", len(times))

    if "latitude" in ds:
        print("Latitude:", ds.latitude.values)

    if "longitude" in ds:
        print("Longitude:", ds.longitude.values)

    ds.close()

print("\n========== CHECK COMPLETE ==========")