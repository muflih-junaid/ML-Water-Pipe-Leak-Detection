
import pandas as pd
from pathlib import Path


# 1. Define paths
RAW_DATA_DIR = Path("../data/raw")
OUTPUT_DIR = Path("../data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Clean dataset
def clean_dataset(data):

    data = data.copy()

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"]
    )

    sensor_columns = data.columns.drop("Timestamp")

    # Convert decimal commas to decimal points
    data[sensor_columns] = (
        data[sensor_columns]
        .replace(",", ".", regex=True)
        .apply(pd.to_numeric)
    )

    return data


# 3. Rename sensor columns
def rename_sensors(data, prefix):

    return data.rename(
        columns=lambda col:
        f"{prefix}_{col}" if col != "Timestamp" else col
    )


# 4. Process one year's dataset
def process_year(year):

    print(f"\n{'=' * 50}")
    print(f"PROCESSING {year} DATASET")
    print(f"{'=' * 50}")

    DATA_DIR = RAW_DATA_DIR / str(year)

    # Load datasets
    pressure = pd.read_csv(
        DATA_DIR / f"{year}_SCADA_Pressures.csv",
        sep=";"
    )

    flow = pd.read_csv(
        DATA_DIR / f"{year}_SCADA_Flows.csv",
        sep=";"
    )

    demand = pd.read_csv(
        DATA_DIR / f"{year}_SCADA_Demands.csv",
        sep=";"
    )

    leakage = pd.read_csv(
        DATA_DIR / f"{year}_Leakages.csv",
        sep=";"
    )

    level = pd.read_csv(
        DATA_DIR / f"{year}_SCADA_Levels.csv",
        sep=";"
    )

    # 5. Clean datasets
    pressure = clean_dataset(pressure)
    flow = clean_dataset(flow)
    demand = clean_dataset(demand)
    leakage = clean_dataset(leakage)
    level = clean_dataset(level)

    # 6. Check duplicate timestamps
    datasets = {
        "pressure": pressure,
        "flow": flow,
        "demand": demand,
        "leakage": leakage,
        "level": level
    }

    for name, data in datasets.items():

        print(f"\n{name.upper()}")
        print("Rows:", len(data))
        print(
            "Duplicate timestamps:",
            data["Timestamp"].duplicated().sum()
        )
        print(
            "Missing timestamps:",
            data["Timestamp"].isna().sum()
        )

    # 7. Rename sensor columns
    pressure = rename_sensors(pressure, "pressure")
    flow = rename_sensors(flow, "flow")
    demand = rename_sensors(demand, "demand")
    level = rename_sensors(level, "level")

    # 8. Merge SCADA measurements
    combined = (
        pressure
        .merge(
            flow,
            on="Timestamp",
            how="inner",
            validate="one_to_one"
        )
        .merge(
            demand,
            on="Timestamp",
            how="inner",
            validate="one_to_one"
        )
        .merge(
            level,
            on="Timestamp",
            how="inner",
            validate="one_to_one"
        )
    )

    # 9. Calculate total leakage
    pipe_columns = leakage.columns.drop("Timestamp")

    leakage["Total_Leakage"] = leakage[
        pipe_columns
    ].sum(
        axis=1,
        min_count=1
    )

    leakage_target = leakage[
        ["Timestamp", "Total_Leakage"]
    ]

    # 10. Merge leakage target
    df = combined.merge(
        leakage_target,
        on="Timestamp",
        how="inner",
        validate="one_to_one"
    )

    # 11. Final dataset validation
    print(f"\nFINAL {year} DATASET")

    print("Shape:", df.shape)

    print(
        "Duplicate timestamps:",
        df["Timestamp"].duplicated().sum()
    )

    print(
        "Missing values:",
        df.isna().sum().sum()
    )

    print("\nTop 10 columns with missing values:")

    print(
        df.isna()
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nDataset preview:")
    print(df.head())

    # 12. Save processed dataset
    output_path = OUTPUT_DIR / f"{year}_combined.csv"

    df.to_csv(
        output_path,
        index=False
    )

    print(f"\n{year} dataset successfully saved!")
    print(f"Location: {output_path}")

    return df


# 13. Process both years
df_2018 = process_year(2018)

df_2019 = process_year(2019)


# 14. Final summary
print("\n" + "=" * 50)
print("BOTH DATASETS PROCESSED SUCCESSFULLY")
print("=" * 50)

print("2018 Shape:", df_2018.shape)
print("2019 Shape:", df_2019.shape)
