import geopandas as gpd
import os

# --------------------------------------------------
# PATHS
# --------------------------------------------------

base_path = r"D:\Users\shahi\Deformation\dataset\Mine"

mines_file = os.path.join(
    base_path,
    "AllChinaCoalMines",
    "AllChinaCoalMines.shp"
)

areas_file = os.path.join(
    base_path,
    "AllChinaCoalMiningAreas",
    "AllChinaCoalMiningAreas.shp"
)

output_dir = os.path.join(base_path, "study_area")
os.makedirs(output_dir, exist_ok=True)


# --------------------------------------------------
# INSAR STUDY AREA
# --------------------------------------------------

# From your GeoTIFF bounds
min_lon = 130.2427037250891
max_lon = 130.36492595027084

min_lat = 42.76618190636509
max_lat = 42.91229302101419


# Create study-area box
from shapely.geometry import box

study_box = box(
    min_lon,
    min_lat,
    max_lon,
    max_lat
)

study_gdf = gpd.GeoDataFrame(
    {"name": ["InSAR Study Area"]},
    geometry=[study_box],
    crs="EPSG:4326"
)


# --------------------------------------------------
# 1. MINE POINTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("PROCESSING COAL MINES")
print("=" * 60)

mines = gpd.read_file(mines_file)

print("Original mines:", len(mines))
print("Original CRS:", mines.crs)

# Convert to WGS84
mines = mines.to_crs("EPSG:4326")

# Select mines inside study area
mines_study = mines[
    mines.geometry.within(study_box)
].copy()

print("Mines inside InSAR area:", len(mines_study))

print("\nMine names:")
print(mines_study[["IDNum", "MineName", "Province",
                    "MineSize", "geometry"]])


# Save
mines_output = os.path.join(
    output_dir,
    "mines_study_area.shp"
)

mines_study.to_file(mines_output)

print("\nSaved:")
print(mines_output)


# --------------------------------------------------
# 2. MINING AREAS
# --------------------------------------------------

print("\n" + "=" * 60)
print("PROCESSING MINING AREAS")
print("=" * 60)

areas = gpd.read_file(areas_file)

print("Original mining areas:", len(areas))
print("Original CRS:", areas.crs)

# Convert to WGS84
areas = areas.to_crs("EPSG:4326")

# Select polygons that intersect study area
areas_study = areas[
    areas.geometry.intersects(study_box)
].copy()

print("Mining areas intersecting InSAR area:",
      len(areas_study))

print("\nMining area information:")
print(
    areas_study[
        ["Rank", "Province", "geometry"]
    ]
)


# Save
areas_output = os.path.join(
    output_dir,
    "mining_areas_study_area.shp"
)

areas_study.to_file(areas_output)

print("\nSaved:")
print(areas_output)


# --------------------------------------------------
# COMPLETE
# --------------------------------------------------

print("\n" + "=" * 60)
print("STUDY AREA MINE EXTRACTION COMPLETE")
print("=" * 60)