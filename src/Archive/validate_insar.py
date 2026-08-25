import rasterio
import numpy as np
import os

folder = r"D:\Users\shahi\Deformation\dataset"

files = sorted(
    f for f in os.listdir(folder)
    if f.endswith(".tif")
)

# Check first, middle and last TIFF

selected = [
    files[0],
    files[len(files)//2],
    files[-1]
]

for filename in selected:

    path = os.path.join(folder, filename)

    with rasterio.open(path) as src:

        data = src.read(1)

        valid = data[np.isfinite(data)]

        print("\n", filename)

        print("Valid pixels:", len(valid))

        print("Minimum:", valid.min())

        print("Maximum:", valid.max())

        print("Mean:", valid.mean())

        print("Std:", valid.std())