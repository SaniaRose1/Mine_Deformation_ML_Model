import rasterio
import numpy as np
import pandas as pd
import os
import re


# ============================================================
# PATHS
# ============================================================

DATASET_FOLDER = r"D:\Users\shahi\Deformation\dataset"

OUTPUT_FILE = r"D:\Users\shahi\Deformation\insar_dataset.csv"


# ============================================================
# FIND TIFF FILES
# ============================================================

tif_files = sorted(
    [
        f for f in os.listdir(DATASET_FOLDER)
        if f.lower().endswith(".tif")
    ]
)

print("Total TIFF files found:", len(tif_files))

if len(tif_files) == 0:
    raise Exception("No TIFF files found.")


# ============================================================
# READ FIRST TIFF
# ============================================================

first_file = os.path.join(DATASET_FOLDER, tif_files[0])

with rasterio.open(first_file) as src:

    width = src.width
    height = src.height
    transform = src.transform
    crs = src.crs

    print("\nRaster information")
    print("------------------")
    print("Width:", width)
    print("Height:", height)
    print("CRS:", crs)


# ============================================================
# CREATE PIXEL ROW/COLUMN GRID
# ============================================================

rows, cols = np.indices((height, width))


# ============================================================
# CONVERT PIXEL COORDINATES TO GEO COORDINATES
# ============================================================

xs, ys = rasterio.transform.xy(
    transform,
    rows,
    cols
)

longitude = np.asarray(xs)
latitude = np.asarray(ys)

# Make sure they have the same 2D shape as the raster
longitude = longitude.reshape(height, width)
latitude = latitude.reshape(height, width)


# ============================================================
# GET VALID PIXELS FROM FIRST TIFF
# ============================================================

with rasterio.open(first_file) as src:

    first_data = src.read(1)


valid_mask = np.isfinite(first_data)

print("\nValid pixels:", valid_mask.sum())


# ============================================================
# EXTRACT VALID COORDINATES
# ============================================================

lat_valid = latitude[valid_mask]

lon_valid = longitude[valid_mask]


# ============================================================
# DELETE OLD CSV IF IT EXISTS
# ============================================================

if os.path.exists(OUTPUT_FILE):

    os.remove(OUTPUT_FILE)

    print("\nOld CSV deleted.")


# ============================================================
# PROCESS ALL TIFF FILES
# ============================================================

total_rows = 0
successful_files = 0


for i, filename in enumerate(tif_files, start=1):

    file_path = os.path.join(
        DATASET_FOLDER,
        filename
    )


    # --------------------------------------------------------
    # Extract date
    # --------------------------------------------------------

    match = re.search(
        r"(\d{8})",
        filename
    )

    if match is None:

        print(
            "Skipping file with invalid date:",
            filename
        )

        continue


    date_string = match.group(1)


    timestamp = pd.to_datetime(
        date_string,
        format="%Y%m%d"
    )


    # --------------------------------------------------------
    # Read raster
    # --------------------------------------------------------

    with rasterio.open(file_path) as src:

        data = src.read(1)


    # --------------------------------------------------------
    # Check dimensions
    # --------------------------------------------------------

    if data.shape != (height, width):

        print(
            "Skipping:",
            filename,
            "| Shape:", data.shape
        )

        continue


    # --------------------------------------------------------
    # Get deformation values
    # --------------------------------------------------------

    deformation = data[valid_mask]


    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    df = pd.DataFrame({

        "timestamp": timestamp,

        "latitude": lat_valid,

        "longitude": lon_valid,

        "deformation": deformation

    })


    # --------------------------------------------------------
    # Save to CSV
    # --------------------------------------------------------

    df.to_csv(

        OUTPUT_FILE,

        mode="a",

        header=(successful_files == 0),

        index=False

    )


    successful_files += 1

    total_rows += len(df)


    print(

        f"[{i}/{len(tif_files)}] "

        f"{filename} -> "

        f"{len(df)} rows"

    )


# ============================================================
# FINAL RESULT
# ============================================================

print("\n======================================")
print("InSAR dataset created successfully!")
print("======================================")

print(
    "Successful TIFF files:",
    successful_files
)

print(
    "Total rows:",
    total_rows
)

print(
    "Output file:",
    OUTPUT_FILE
)