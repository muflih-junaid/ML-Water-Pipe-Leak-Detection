
#!/usr/bin/env python3
"""
Chronological train/validation/test splitting.

Input:
    ../data/processed/features/engineered_dataset.csv

Output:
    ../data/processed/split/
        X_train.csv
        y_train.csv
        X_val.csv
        y_val.csv
        X_test.csv
        y_test.csv
        timestamps_train.csv
        timestamps_val.csv
        timestamps_test.csv
        split_summary.csv

Split:
    Training:   Before 2018-10-01
    Validation: 2018-10-01 to 2019-01-01
    Testing:    2019-01-01 onwards

No random shuffling is performed.
No scaling or model training is performed.
"""

import pandas as pd

from pathlib import Path


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

DATA_DIR = Path("../data/processed")

INPUT_FILE = DATA_DIR / "features" / "engineered_dataset.csv"
OUTPUT_DIR = DATA_DIR / "split"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Leakage"

TRAIN_END = pd.Timestamp("2018-10-01")
TEST_START = pd.Timestamp("2019-01-01")


# ---------------------------------------------------------
# 2. Load engineered dataset
# ---------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Engineered dataset not found: {INPUT_FILE.resolve()}"
    )

df = pd.read_csv(INPUT_FILE)

if "Timestamp" not in df.columns:
    raise ValueError("Timestamp column is missing.")

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' is missing.")

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="raise"
)

df = df.sort_values("Timestamp").reset_index(drop=True)

if df["Timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps found.")

if df.isna().any().any():
    raise ValueError(
        "Missing values found in engineered dataset. "
        "Resolve them before splitting."
    )

print("Engineered dataset loaded successfully.")
print("Original dataset shape:", df.shape)


# ---------------------------------------------------------
# 3. Separate input features (X) and target (y)
# ---------------------------------------------------------

# Timestamp is kept separately, not used as a model feature.
timestamps = df["Timestamp"]

X = df.drop(columns=["Timestamp", TARGET])
y = df[TARGET]

if X.empty:
    raise ValueError("No input features found.")

if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
    raise ValueError("Non-numeric columns found in feature matrix.")

if not pd.api.types.is_numeric_dtype(y.dtype):
    raise ValueError("Target column must be numeric.")


# ---------------------------------------------------------
# 4. Define chronological split boundaries
# ---------------------------------------------------------

train_mask = timestamps < TRAIN_END

val_mask = (
    (timestamps >= TRAIN_END) &
    (timestamps < TEST_START)
)

test_mask = timestamps >= TEST_START


# ---------------------------------------------------------
# 5. Create train, validation and test datasets
# ---------------------------------------------------------

X_train = X.loc[train_mask].reset_index(drop=True)
y_train = y.loc[train_mask].reset_index(drop=True)
timestamps_train = timestamps.loc[train_mask].reset_index(drop=True)

X_val = X.loc[val_mask].reset_index(drop=True)
y_val = y.loc[val_mask].reset_index(drop=True)
timestamps_val = timestamps.loc[val_mask].reset_index(drop=True)

X_test = X.loc[test_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)
timestamps_test = timestamps.loc[test_mask].reset_index(drop=True)


# ---------------------------------------------------------
# 6. Validate the split
# ---------------------------------------------------------

if X_train.empty or X_val.empty or X_test.empty:
    raise ValueError(
        "One or more splits are empty. Check the dataset dates "
        "and split boundaries."
    )

if not (
    timestamps_train.max() < timestamps_val.min()
    and timestamps_val.max() < timestamps_test.min()
):
    raise ValueError("Chronological split validation failed.")

if not (
    len(X_train) + len(X_val) + len(X_test) == len(X)
):
    raise ValueError("Some rows were lost during splitting.")

if not (
    len(X_train) == len(y_train) == len(timestamps_train)
    and len(X_val) == len(y_val) == len(timestamps_val)
    and len(X_test) == len(y_test) == len(timestamps_test)
):
    raise ValueError("Feature, target and timestamp row counts do not match.")


# ---------------------------------------------------------
# 7. Save split datasets
# ---------------------------------------------------------

datasets = {
    "X_train.csv": X_train,
    "y_train.csv": y_train.to_frame(),
    "X_val.csv": X_val,
    "y_val.csv": y_val.to_frame(),
    "X_test.csv": X_test,
    "y_test.csv": y_test.to_frame(),
}

for filename, dataset in datasets.items():
    dataset.to_csv(OUTPUT_DIR / filename, index=False)

# Save timestamps separately so they are not accidentally
# included as input features during preprocessing.
timestamps_train.to_frame("Timestamp").to_csv(
    OUTPUT_DIR / "timestamps_train.csv", index=False
)

timestamps_val.to_frame("Timestamp").to_csv(
    OUTPUT_DIR / "timestamps_val.csv", index=False
)

timestamps_test.to_frame("Timestamp").to_csv(
    OUTPUT_DIR / "timestamps_test.csv", index=False
)


# ---------------------------------------------------------
# 8. Save split summary
# ---------------------------------------------------------

summary = pd.DataFrame([
    {
        "dataset": "Training",
        "rows": len(X_train),
        "start": timestamps_train.min(),
        "end": timestamps_train.max(),
        "features": X_train.shape[1],
    },
    {
        "dataset": "Validation",
        "rows": len(X_val),
        "start": timestamps_val.min(),
        "end": timestamps_val.max(),
        "features": X_val.shape[1],
    },
    {
        "dataset": "Testing",
        "rows": len(X_test),
        "start": timestamps_test.min(),
        "end": timestamps_test.max(),
        "features": X_test.shape[1],
    },
])

summary.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)


# ---------------------------------------------------------
# 9. Display results
# ---------------------------------------------------------

print("\nChronological splitting completed successfully.")

print("\nSplit summary:")
print(summary.to_string(index=False))

print("\nFeature matrix shapes:")
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

print("\nTarget shapes:")
print("y_train:", y_train.shape)
print("y_val:  ", y_val.shape)
print("y_test: ", y_test.shape)

print("\nOutput directory:", OUTPUT_DIR.resolve())
