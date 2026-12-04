import pandas as pd

for file_name in ["train.csv", "valid.csv"]:
    print("\nFILE:", file_name)

    data = pd.read_csv(file_name)

    print("Columns:", data.columns.tolist())
    print("First 5 rows:")
    print(data.head())
    print("Total rows:", len(data))