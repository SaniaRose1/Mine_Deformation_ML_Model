import rasterio
import numpy as np

file_path = r"D:\Users\shahi\Deformation\dataset\20191119.tif"

with rasterio.open(file_path) as src:

    print("Width:", src.width)
    print("Height:", src.height)
    print("Bands:", src.count)
    print("CRS:", src.crs)
    print("Bounds:", src.bounds)
    print("Transform:", src.transform)
    print("Data type:", src.dtypes)

    data = src.read(1)

    print("Minimum:", np.nanmin(data))
    print("Maximum:", np.nanmax(data))


# ============================================================
# DATA INFORMATION
# ============================================================

valid_data = data[np.isfinite(data)]

print("\n========== DATA INFORMATION ==========")

print("Total pixels:", data.size)
print("NaN pixels:", np.isnan(data).sum())
print("Valid pixels:", len(valid_data))

print("Minimum:", valid_data.min())
print("Maximum:", valid_data.max())
print("Mean:", valid_data.mean())
print("Median:", np.median(valid_data))
print("Standard deviation:", valid_data.std())


# ============================================================
# BAND INFORMATION
# ============================================================

with rasterio.open(file_path) as src:

    print("\n========== BAND INFORMATION ==========")

    print("Units:", src.units)
    print("Nodata:", src.nodata)
    print("Scale:", src.scales)
    print("Offset:", src.offsets)
    print("Band description:", src.descriptions)
