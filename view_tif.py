import rasterio
import matplotlib.pyplot as plt
import numpy as np

file_path = r"D:\Users\shahi\Deformation\dataset\20170708.tif"

with rasterio.open(file_path) as src:

    data = src.read(1)

    data = np.where(np.isfinite(data), data, np.nan)

    plt.figure(figsize=(10, 8))

    plt.imshow(data)

    plt.colorbar(label="Raster Value")

    plt.title("Hunchun InSAR - 2017-07-08")

    plt.xlabel("Pixel X")
    plt.ylabel("Pixel Y")

    plt.show()