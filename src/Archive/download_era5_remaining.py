import cdsapi
import os

client = cdsapi.Client()

output_dir = r"D:\Users\shahi\Deformation\dataset\era5"
os.makedirs(output_dir, exist_ok=True)

years = ["2018", "2019", "2020", "2021"]

months = [
    "01", "02", "03", "04", "05", "06",
    "07", "08", "09", "10", "11", "12"
]

days = [
    "01", "02", "03", "04", "05", "06", "07",
    "08", "09", "10", "11", "12", "13", "14",
    "15", "16", "17", "18", "19", "20", "21",
    "22", "23", "24", "25", "26", "27", "28",
    "29", "30", "31"
]

times = [
    "00:00", "01:00", "02:00", "03:00",
    "04:00", "05:00", "06:00", "07:00",
    "08:00", "09:00", "10:00", "11:00",
    "12:00", "13:00", "14:00", "15:00",
    "16:00", "17:00", "18:00", "19:00",
    "20:00", "21:00", "22:00", "23:00"
]

variables = {
    "temperature": ["2m_temperature"],
    "precipitation": ["total_precipitation"]
}

for year in years:

    for name, variable in variables.items():

        output_file = os.path.join(
            output_dir,
            f"{name}_{year}.nc"
        )

        print("\n======================================")
        print(f"Downloading {name} for {year}")
        print("======================================")

        request = {
            "product_type": ["reanalysis"],
            "variable": variable,
            "year": [year],
            "month": months,
            "day": days,
            "time": times,
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": [43, 130, 42.5, 130.5]
        }

        client.retrieve(
            "reanalysis-era5-single-levels",
            request,
            output_file
        )

        print(f"Completed: {output_file}")

print("\n======================================")
print("ALL ERA5 DOWNLOADS COMPLETED")
print("======================================")