import xarray as xr

file_path = r"D:\Users\shahi\Deformation\dataset\era5\temperature_2017.nc"

ds = xr.open_dataset(file_path)

print("\n========== ERA5 DATASET ==========")
print(ds)

print("\n========== VARIABLES ==========")
print(list(ds.data_vars))

print("\n========== COORDINATES ==========")
print(list(ds.coords))

print("\n========== DIMENSIONS ==========")
print(ds.dims)

print("\n========== TEMPERATURE ==========")
if "t2m" in ds:
    print(ds["t2m"])

print("\n========== PRECIPITATION ==========")
if "tp" in ds:
    print(ds["tp"])

ds.close()