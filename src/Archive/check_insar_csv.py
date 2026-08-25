import pandas as pd

file_path = r"D:\Users\shahi\Deformation\insar_dataset.csv"

# Read only selected rows from different parts of the file
df = pd.read_csv(
    file_path,
    skiprows=lambda x: x not in [0, 1, 394925, 394926, 50155346, 50155347]
)

print(df)