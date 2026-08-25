import geopandas as gpd
import os

base_path = r"D:\Users\shahi\Deformation\dataset\Mine"

files = {
    "MINES": os.path.join(
        base_path,
        "AllChinaCoalMines",
        "AllChinaCoalMines.shp"
    ),
    "MINING AREAS": os.path.join(
        base_path,
        "AllChinaCoalMiningAreas",
        "AllChinaCoalMiningAreas.shp"
    )
}

for name, file_path in files.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("File:", file_path)

    if not os.path.exists(file_path):
        print("ERROR: File not found!")
        continue

    gdf = gpd.read_file(file_path)

    print("\nNumber of features:", len(gdf))

    print("\nCRS:")
    print(gdf.crs)

    print("\nGeometry type:")
    print(gdf.geom_type.value_counts())

    print("\nColumns:")
    print(list(gdf.columns))

    print("\nFirst 5 rows:")
    print(gdf.head())

    print("\nBounds:")
    print(gdf.total_bounds)

    print("\nMissing values:")
    print(gdf.isnull().sum())

print("\n" + "=" * 60)
print("MINE GIS INSPECTION COMPLETE")
print("=" * 60)