import os
import glob
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import geopandas as gpd
from shapely.geometry import Point
from pyproj import Transformer


# ============================================================
# PATHS
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

INSAR_DIR = os.path.join(BASE, "dataset", "insar")
ERA5_DIR = os.path.join(BASE, "dataset", "era5")

MINE_FILE = os.path.join(
    BASE,
    "dataset",
    "Mine",
    "study_area",
    "mines_study_area.shp"
)

AREA_FILE = os.path.join(
    BASE,
    "dataset",
    "Mine",
    "study_area",
    "mining_areas_study_area.shp"
)

OUTPUT_DIR = os.path.join(BASE, "dataset", "final")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "final_insar_era5_mine_dataset.csv"
)


# ============================================================
# 1. LOAD MINE DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING MINE DATA")
print("=" * 60)

mines = gpd.read_file(MINE_FILE)
areas = gpd.read_file(AREA_FILE)

print("Mines:", len(mines))
print("Mining areas:", len(areas))


# Convert to WGS84
mines = mines.to_crs("EPSG:4326")
areas = areas.to_crs("EPSG:4326")


# ============================================================
# 2. PROJECT TO METRIC CRS FOR DISTANCE CALCULATION
# ============================================================

# Study area is around longitude 130E.
# UTM Zone 52N is appropriate.

mines_metric = mines.to_crs("EPSG:32652")
areas_metric = areas.to_crs("EPSG:32652")


# ============================================================
# 3. LOAD ERA5 DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING ERA5")
print("=" * 60)


def load_era5(year):

    temperature_file = os.path.join(
        ERA5_DIR,
        f"temperature_{year}.nc"
    )

    precipitation_file = os.path.join(
        ERA5_DIR,
        f"precipitation_{year}.nc"
    )

    if not os.path.exists(temperature_file):
        print(f"WARNING: Missing temperature file for {year}")
        return None

    if not os.path.exists(precipitation_file):
        print(f"WARNING: Missing precipitation file for {year}")
        return None

    print(f"Loading ERA5 {year}...")

    temp_ds = xr.open_dataset(temperature_file)
    precip_ds = xr.open_dataset(precipitation_file)

    # --------------------------------------------------------
    # Temperature
    # ERA5 t2m = Kelvin
    # Convert to Celsius
    # --------------------------------------------------------

    temperature = temp_ds["t2m"] - 273.15

    # Daily mean temperature
    daily_temperature = temperature.resample(
        valid_time="1D"
    ).mean()

    # --------------------------------------------------------
    # Precipitation
    # ERA5 tp = meters
    # Convert to millimeters
    # --------------------------------------------------------

    precipitation = precip_ds["tp"]

    # Daily precipitation
    daily_precipitation = precipitation.resample(
        valid_time="1D"
    ).sum()

    daily_precipitation = daily_precipitation * 1000

    # Convert to pandas DataFrames
    temp_df = daily_temperature.to_dataframe(
        name="temperature_C"
    ).reset_index()

    precip_df = daily_precipitation.to_dataframe(
        name="precipitation_mm"
    ).reset_index()

    # Remove unnecessary coordinate columns
    temp_df = temp_df[
        ["valid_time", "latitude", "longitude", "temperature_C"]
    ]

    precip_df = precip_df[
        ["valid_time", "latitude", "longitude", "precipitation_mm"]
    ]

    # Merge temperature + precipitation
    weather = pd.merge(
        temp_df,
        precip_df,
        on=["valid_time", "latitude", "longitude"],
        how="inner"
    )

    weather["timestamp"] = pd.to_datetime(
        weather["valid_time"]
    ).dt.strftime("%Y-%m-%d")

    weather = weather.drop(
        columns=["valid_time"]
    )

    print(
        f"{year}: {len(weather)} daily weather-grid records"
    )

    temp_ds.close()
    precip_ds.close()

    return weather


# ============================================================
# 4. LOAD ALL ERA5 YEARS
# ============================================================

weather_list = []

for year in range(2017, 2022):

    weather = load_era5(year)

    if weather is not None:
        weather_list.append(weather)


weather_all = pd.concat(
    weather_list,
    ignore_index=True
)

print("\nTotal ERA5 daily records:", len(weather_all))


# ============================================================
# 5. PREPARE ERA5 GRID
# ============================================================

era5_grid = (
    weather_all[
        ["latitude", "longitude"]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)

print("\nERA5 grid points:", len(era5_grid))

print(era5_grid)


# ============================================================
# 6. FUNCTION: FIND NEAREST ERA5 GRID POINT
# ============================================================

def nearest_era5_grid(latitudes, longitudes):

    lat_grid = era5_grid["latitude"].values
    lon_grid = era5_grid["longitude"].values

    result_lat = []
    result_lon = []

    for lat, lon in zip(latitudes, longitudes):

        distance = (
            (lat_grid - lat) ** 2
            +
            (lon_grid - lon) ** 2
        )

        idx = np.argmin(distance)

        result_lat.append(
            lat_grid[idx]
        )

        result_lon.append(
            lon_grid[idx]
        )

    return (
        np.array(result_lat),
        np.array(result_lon)
    )


# ============================================================
# 7. FUNCTION: CALCULATE MINE DISTANCES
# ============================================================

# Transformer:
# WGS84 -> UTM 52N

transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32652",
    always_xy=True
)


def calculate_distances(latitudes, longitudes):

    x, y = transformer.transform(
        longitudes,
        latitudes
    )

    result_mine_distance = np.zeros(
        len(latitudes)
    )

    result_area_distance = np.zeros(
        len(latitudes)
    )

    mine_geometries = list(
        mines_metric.geometry
    )

    area_geometries = list(
        areas_metric.geometry
    )

    for i in range(len(latitudes)):

        point = Point(
            x[i],
            y[i]
        )

        # Distance to nearest mine
        mine_distances = [
            point.distance(geom)
            for geom in mine_geometries
        ]

        # Distance to nearest mining area
        area_distances = [
            point.distance(geom)
            for geom in area_geometries
        ]

        result_mine_distance[i] = (
            min(mine_distances) / 1000
        )

        result_area_distance[i] = (
            min(area_distances) / 1000
        )

    return (
        result_mine_distance,
        result_area_distance
    )


# ============================================================
# 8. FIND ALL INSAR TIFF FILES
# ============================================================

tif_files = sorted(
    glob.glob(
        os.path.join(
            INSAR_DIR,
            "*.tif"
        )
    )
)

print("\n" + "=" * 60)
print("INSAR FILES")
print("=" * 60)

print("Total TIFF files:", len(tif_files))


# ============================================================
# 9. PROCESS EACH TIFF
# ============================================================

first_file = True

total_rows = 0

for file_number, tif_file in enumerate(
    tif_files,
    start=1
):

    filename = os.path.basename(
        tif_file
    )

    # --------------------------------------------------------
    # Date from filename
    # Example: 20170708.tif
    # --------------------------------------------------------

    date_string = filename.replace(
        ".tif",
        ""
    )

    timestamp = pd.to_datetime(
        date_string,
        format="%Y%m%d"
    ).strftime("%Y-%m-%d")

    year = int(
        timestamp[:4]
    )

    print("\n" + "-" * 60)

    print(
        f"[{file_number}/{len(tif_files)}] "
        f"{filename}"
    )

    # --------------------------------------------------------
    # Check ERA5 date
    # --------------------------------------------------------

    daily_weather = weather_all[
        weather_all["timestamp"] == timestamp
    ].copy()

    if daily_weather.empty:

        print(
            "WARNING: ERA5 data missing for",
            timestamp
        )

        continue

    # --------------------------------------------------------
    # Read InSAR raster
    # --------------------------------------------------------

    with rasterio.open(tif_file) as src:

        deformation = src.read(1)

        transform = src.transform

        height = src.height
        width = src.width

        # Create row/column indices
        rows, cols = np.indices(
            (height, width)
        )

        # Convert pixels to geographic coordinates
        longitudes, latitudes = rasterio.transform.xy(
            transform,
            rows,
            cols
        )

        latitudes = np.asarray(
            latitudes
        )

        longitudes = np.asarray(
            longitudes
        )

        deformation = np.asarray(
            deformation
        )

    # --------------------------------------------------------
    # Flatten arrays
    # --------------------------------------------------------

    deformation_flat = deformation.ravel()
    lat_flat = latitudes.ravel()
    lon_flat = longitudes.ravel()

    # --------------------------------------------------------
    # Remove invalid values
    # --------------------------------------------------------

    valid = np.isfinite(
        deformation_flat
    )

    deformation_flat = deformation_flat[
        valid
    ]

    lat_flat = lat_flat[
        valid
    ]

    lon_flat = lon_flat[
        valid
    ]

    print(
        "Valid pixels:",
        len(deformation_flat)
    )

    # --------------------------------------------------------
    # Find nearest ERA5 grid point
    # --------------------------------------------------------

    era_lat, era_lon = nearest_era5_grid(
        lat_flat,
        lon_flat
    )

    # --------------------------------------------------------
    # Create weather lookup
    # --------------------------------------------------------

    daily_weather = daily_weather.rename(
        columns={
            "latitude": "era_latitude",
            "longitude": "era_longitude"
        }
    )

    pixel_weather = pd.DataFrame({
        "era_latitude": era_lat,
        "era_longitude": era_lon
    })

    pixel_weather = pixel_weather.merge(
        daily_weather[
            [
                "era_latitude",
                "era_longitude",
                "temperature_C",
                "precipitation_mm"
            ]
        ],
        on=[
            "era_latitude",
            "era_longitude"
        ],
        how="left"
    )

    # --------------------------------------------------------
    # Mine distances
    # --------------------------------------------------------

    mine_distance, area_distance = (
        calculate_distances(
            lat_flat,
            lon_flat
        )
    )

    # --------------------------------------------------------
    # Create final dataframe
    # --------------------------------------------------------

    final_df = pd.DataFrame({

        "timestamp": timestamp,

        "latitude": lat_flat,

        "longitude": lon_flat,

        "deformation": deformation_flat,

        "temperature_C":
            pixel_weather[
                "temperature_C"
            ].values,

        "precipitation_mm":
            pixel_weather[
                "precipitation_mm"
            ].values,

        "distance_to_mine_km":
            mine_distance,

        "distance_to_mining_area_km":
            area_distance
    })

    # --------------------------------------------------------
    # Check missing weather
    # --------------------------------------------------------

    missing_temperature = (
        final_df[
            "temperature_C"
        ].isna().sum()
    )

    missing_precipitation = (
        final_df[
            "precipitation_mm"
        ].isna().sum()
    )

    if (
        missing_temperature > 0
        or
        missing_precipitation > 0
    ):

        print(
            "WARNING: Missing weather values:",
            missing_temperature,
            missing_precipitation
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    final_df.to_csv(
        OUTPUT_FILE,
        mode="w" if first_file else "a",
        header=first_file,
        index=False
    )

    first_file = False

    total_rows += len(final_df)

    print(
        "Rows written:",
        len(final_df)
    )

    print(
        "Total rows so far:",
        total_rows
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("FINAL DATASET CREATED")
print("=" * 60)

print(
    "Total rows:",
    total_rows
)

print(
    "Output:",
    OUTPUT_FILE
)

print("\nColumns:")

print([
    "timestamp",
    "latitude",
    "longitude",
    "deformation",
    "temperature_C",
    "precipitation_mm",
    "distance_to_mine_km",
    "distance_to_mining_area_km"
])

print("=" * 60)