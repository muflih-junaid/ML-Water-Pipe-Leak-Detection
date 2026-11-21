
#!/usr/bin/env python3
"""
Preprocessing for the BattLeDIM L-Town leakage-estimation project.

Input:
    ../data/processed/split/
        X_train.csv
        X_val.csv
        X_test.csv
        y_train.csv
        y_val.csv
        y_test.csv

Output:
    ../data/processed/preprocessed/
        X_train_scaled.csv
        X_val_scaled.csv
        X_test_scaled.csv
        y_train.csv
        y_val.csv
        y_test.csv
        standard_scaler.joblib

IMPORTANT:
    - StandardScaler is fitted ONLY on X_train.
    - The same fitted scaler transforms validation and test data.
    - Target values (Total_Leakage) are NOT scaled.
    - Original split datasets are not modified.
"""

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

DATA_DIR = Path("../data/processed")

INPUT_DIR = DATA_DIR / "split"
OUTPUT_DIR = DATA_DIR / "preprocessed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. Load datasets
# ---------------------------------------------------------

required_files = [
    "X_train.csv",
    "X_val.csv",
    "X_test.csv",
    "y_train.csv",
    "y_val.csv",
    "y_test.csv",
]

for filename in required_files:
    file_path = INPUT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path.resolve()}"
        )

X_train = pd.read_csv(INPUT_DIR / "X_train.csv")
X_val = pd.read_csv(INPUT_DIR / "X_val.csv")
X_test = pd.read_csv(INPUT_DIR / "X_test.csv")

y_train = pd.read_csv(INPUT_DIR / "y_train.csv")
y_val = pd.read_csv(INPUT_DIR / "y_val.csv")
y_test = pd.read_csv(INPUT_DIR / "y_test.csv")


# ---------------------------------------------------------
# 3. Validate input datasets
# ---------------------------------------------------------

print("Datasets loaded successfully.")

print("\nOriginal dataset shapes:")
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

if X_train.empty or X_val.empty or X_test.empty:
    raise ValueError("One or more feature datasets are empty.")

if X_train.columns.tolist() != X_val.columns.tolist():
    raise ValueError("Training and validation feature columns do not match.")

if X_train.columns.tolist() != X_test.columns.tolist():
    raise ValueError("Training and testing feature columns do not match.")

if not (
    len(X_train) == len(y_train)
    and len(X_val) == len(y_val)
    and len(X_test) == len(y_test)
):
    raise ValueError("Feature and target row counts do not match.")

for name, dataset in [
    ("X_train", X_train),
    ("X_val", X_val),
    ("X_test", X_test),
    ("y_train", y_train),
    ("y_val", y_val),
    ("y_test", y_test),
]:
    if dataset.isna().any().any():
        raise ValueError(f"Missing values found in {name}.")

    if not np.isfinite(dataset.to_numpy(dtype=float)).all():
        raise ValueError(f"Infinite or non-finite values found in {name}.")

if y_train.shape[1] != 1 or y_val.shape[1] != 1 or y_test.shape[1] != 1:
    raise ValueError("Each target file must contain exactly one column.")


# ---------------------------------------------------------
# 4. Create and fit StandardScaler
# ---------------------------------------------------------

scaler = StandardScaler()

# Learn the mean and standard deviation from training data ONLY.
X_train_scaled_array = scaler.fit_transform(X_train)

print("\nStandardScaler fitted using training data only.")


# ---------------------------------------------------------
# 5. Transform validation and test datasets
# ---------------------------------------------------------

# Do NOT call fit() or fit_transform() on validation/test data.
X_val_scaled_array = scaler.transform(X_val)
X_test_scaled_array = scaler.transform(X_test)


# ---------------------------------------------------------
# 6. Convert scaled arrays back to DataFrames
# ---------------------------------------------------------

X_train_scaled = pd.DataFrame(
    X_train_scaled_array,
    columns=X_train.columns
)

X_val_scaled = pd.DataFrame(
    X_val_scaled_array,
    columns=X_val.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled_array,
    columns=X_test.columns
)


# ---------------------------------------------------------
# 7. Validate scaled datasets
# ---------------------------------------------------------

for name, dataset in [
    ("X_train_scaled", X_train_scaled),
    ("X_val_scaled", X_val_scaled),
    ("X_test_scaled", X_test_scaled),
]:
    if not np.isfinite(dataset.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite values found in {name}.")

print("\nScaling completed successfully.")

print("\nScaled dataset shapes:")
print("X_train_scaled:", X_train_scaled.shape)
print("X_val_scaled:  ", X_val_scaled.shape)
print("X_test_scaled: ", X_test_scaled.shape)


# ---------------------------------------------------------
# 8. Save scaled feature datasets
# ---------------------------------------------------------

X_train_scaled.to_csv(
    OUTPUT_DIR / "X_train_scaled.csv",
    index=False
)

X_val_scaled.to_csv(
    OUTPUT_DIR / "X_val_scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    OUTPUT_DIR / "X_test_scaled.csv",
    index=False
)


# ---------------------------------------------------------
# 9. Save original target datasets (unscaled)
# ---------------------------------------------------------

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_val.to_csv(OUTPUT_DIR / "y_val.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)


# ---------------------------------------------------------
# 10. Save fitted scaler
# ---------------------------------------------------------

joblib.dump(
    {
        "scaler": scaler,
        "feature_columns": X_train.columns.tolist(),
        "scaler_type": "StandardScaler",
    },
    OUTPUT_DIR / "standard_scaler.joblib"
)


# ---------------------------------------------------------
# 11. Display preprocessing summary
# ---------------------------------------------------------

summary = pd.DataFrame([
    {
        "dataset": "Training",
        "rows": len(X_train_scaled),
        "features": X_train_scaled.shape[1],
    },
    {
        "dataset": "Validation",
        "rows": len(X_val_scaled),
        "features": X_val_scaled.shape[1],
    },
    {
        "dataset": "Testing",
        "rows": len(X_test_scaled),
        "features": X_test_scaled.shape[1],
    },
])

summary.to_csv(
    OUTPUT_DIR / "preprocessing_summary.csv",
    index=False
)

print("\nPreprocessing summary:")
print(summary.to_string(index=False))

print("\nSaved outputs to:", OUTPUT_DIR.resolve())
print("Saved fitted scaler: standard_scaler.joblib")

print("\nPreprocessing completed successfully.")
