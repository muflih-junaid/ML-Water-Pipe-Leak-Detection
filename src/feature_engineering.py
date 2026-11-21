#!/usr/bin/env python3
"""
Feature engineering for the BattLeDIM L-Town leakage-estimation project.

Input:
    ../data/processed/2018_combined.csv
    ../data/processed/2019_combined.csv

Output:
    ../data/processed/features/engineered_dataset.csv
    ../data/processed/features/feature_dictionary.csv
    ../data/processed/features/fe_fitted_objects.joblib

This script ONLY creates features. It does NOT split the data, scale the
final feature matrix, or train the final leakage-prediction models.

Learned feature transformations are fitted using rows before 2018-10-01 only.
"""

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

DATA_DIR = Path("../data/processed")
OUT_DIR = DATA_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Total_Leakage"
FIT_END = "2018-10-01"  # training period: before this timestamp

# Dataset interval is 5 minutes.
H = 12
D = 24 * H
W = 7 * D


# ---------------------------------------------------------------------
# 2. Load the combined 2018 and 2019 datasets
# ---------------------------------------------------------------------

files = [
    DATA_DIR / "2018_combined.csv",
    DATA_DIR / "2019_combined.csv",
]

for file in files:
    if not file.exists():
        raise FileNotFoundError(f"Required input file not found: {file.resolve()}")

df = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)

if "Timestamp" not in df.columns:
    raise ValueError("The combined datasets must contain a 'Timestamp' column.")

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' is missing.")

df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="raise")
df = df.sort_values("Timestamp").set_index("Timestamp")

if not df.index.is_unique:
    raise ValueError("Duplicate timestamps found.")

# Lags and rolling windows below assume one row represents exactly 5 minutes.
time_steps = df.index.to_series().diff().dropna()
unexpected_steps = time_steps[time_steps != pd.Timedelta(minutes=5)]

if not unexpected_steps.empty:
    print("Unexpected time intervals found:")
    print(unexpected_steps.value_counts().head(10))
    raise ValueError(
        "The time series is not continuous at 5-minute intervals. "
        "Investigate missing timestamps before generating lag/rolling features."
    )

# Detect sensor columns.
P = [c for c in df.columns if c.startswith("pressure_")]
FL = [c for c in df.columns if c.startswith("flow_")]
DM = [c for c in df.columns if c.startswith("demand_")]
LV = [c for c in df.columns if c.startswith("level_")]

RAW = P + FL + DM + LV

if not P or not FL or not DM or not LV:
    raise ValueError(
        "Could not detect all sensor groups. Check pressure_, flow_, "
        "demand_, and level_ column prefixes."
    )

required_columns = ["flow_p227", "flow_p235", "flow_PUMP_1", "level_T1"]
missing_required = [c for c in required_columns if c not in df.columns]
if missing_required:
    raise ValueError(f"Required sensor columns are missing: {missing_required}")

# Convert sensor/target values to numeric.
for col in RAW + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print(f"Rows: {len(df)}")
print(f"Pressure sensors: {len(P)}")
print(f"Flow sensors: {len(FL)}")
print(f"Demand sensors: {len(DM)}")
print(f"Level sensors: {len(LV)}")
print(f"Years: {sorted(df.index.year.unique())}")

# The target is not used to construct the features.
if df[TARGET].isna().any():
    raise ValueError("Target contains missing values. Resolve these before continuing.")

# Training-only fitting window for learned feature transformations.
train_mask = df.index < pd.Timestamp(FIT_END)
if train_mask.sum() == 0:
    raise ValueError("No rows exist before FIT_END; check the timestamps and FIT_END.")

idx = df.index


# ---------------------------------------------------------------------
# 3. Feature storage helper
# ---------------------------------------------------------------------

FEATURES = {}
FEATURE_DICTIONARY = []


def add_feature(group, name, values, formula, unit):
    """Add one feature while preserving the original timestamp index."""
    column_name = f"{group}__{name}"

    if isinstance(values, pd.Series):
        series = values.reindex(idx)
    else:
        series = pd.Series(values, index=idx)

    FEATURES[column_name] = pd.to_numeric(series, errors="coerce").astype("float32")
    FEATURE_DICTIONARY.append(
        {
            "feature": column_name,
            "group": group,
            "formula": formula,
            "unit": unit,
        }
    )


# ---------------------------------------------------------------------
# 4. G0 - Raw sensor readings
# ---------------------------------------------------------------------

for col in RAW:
    unit = "m" if col.startswith(("pressure_", "level_")) else "m3/h"
    add_feature("G0", col, df[col], "raw sensor reading at time t", unit)


# ---------------------------------------------------------------------
# 5. Base variables used by several feature groups
# ---------------------------------------------------------------------

B = pd.DataFrame(index=idx)

B["inflow"] = df["flow_p227"] + df["flow_p235"]
B["pump"] = df["flow_PUMP_1"]
B["demand"] = df[DM].sum(axis=1, min_count=1)
B["pump_minus_demand"] = B["pump"] - B["demand"]
B["p_mean"] = df[P].mean(axis=1)
B["p_min"] = df[P].min(axis=1)
B["level"] = df["level_T1"]

UNITS = {
    "inflow": "m3/h",
    "pump": "m3/h",
    "demand": "m3/h",
    "pump_minus_demand": "m3/h",
    "p_mean": "m",
    "p_min": "m",
    "level": "m",
}


# ---------------------------------------------------------------------
# 6. G4 - Water-balance features
# ---------------------------------------------------------------------

add_feature("G4", "inflow", B["inflow"], "flow_p227 + flow_p235", "m3/h")
add_feature("G4", "demand_sum", B["demand"], "sum of demand sensor readings", "m3/h")
add_feature(
    "G4", "pump_minus_demand", B["pump_minus_demand"],
    "flow_PUMP_1 - demand_sum", "m3/h"
)
add_feature(
    "G4", "inflow_minus_demand", B["inflow"] - B["demand"],
    "inflow - demand_sum", "m3/h"
)
add_feature(
    "G4", "level_change_1h", B["level"].diff(H),
    "level_T1(t) - level_T1(t-1 hour)", "m"
)

# Threshold is learned from the training period only.
pump_threshold = 0.05 * B.loc[train_mask, "pump"].quantile(0.99)
add_feature(
    "G4", "pump_on", (B["pump"] > pump_threshold).astype(float),
    f"1 when flow_PUMP_1 > training-derived threshold ({pump_threshold:.4f})",
    "0/1"
)


# ---------------------------------------------------------------------
# 7. G3 - Cross-sensor pressure features
# ---------------------------------------------------------------------

add_feature("G3", "p_mean", B["p_mean"], "mean of all pressure sensors", "m")
add_feature("G3", "p_std", df[P].std(axis=1), "standard deviation across pressure sensors", "m")
add_feature("G3", "p_min", B["p_min"], "minimum pressure across sensors", "m")

for col in P:
    add_feature(
        "G3", f"{col}_minus_mean", df[col] - B["p_mean"],
        f"{col} - network mean pressure", "m"
    )


# ---------------------------------------------------------------------
# 8. G5 - Time/calendar features
# ---------------------------------------------------------------------

hour = idx.hour + idx.minute / 60.0
day_of_week = idx.dayofweek

add_feature("G5", "hour_sin", np.sin(2 * np.pi * hour / 24), "sin(2*pi*hour/24)", "-")
add_feature("G5", "hour_cos", np.cos(2 * np.pi * hour / 24), "cos(2*pi*hour/24)", "-")
add_feature("G5", "hour_sin2", np.sin(4 * np.pi * hour / 24), "sin(4*pi*hour/24)", "-")
add_feature("G5", "hour_cos2", np.cos(4 * np.pi * hour / 24), "cos(4*pi*hour/24)", "-")
add_feature("G5", "dow_sin", np.sin(2 * np.pi * day_of_week / 7), "sin(2*pi*day_of_week/7)", "-")
add_feature("G5", "dow_cos", np.cos(2 * np.pi * day_of_week / 7), "cos(2*pi*day_of_week/7)", "-")
add_feature("G5", "weekend", (day_of_week >= 5).astype(float), "1 for Saturday or Sunday", "0/1")


# ---------------------------------------------------------------------
# 9. G1 - Lag and change features
# ---------------------------------------------------------------------

LAGS = {"5min": 1, "15min": 3, "1h": H}

for variable in B.columns:
    for lag_name, periods in LAGS.items():
        add_feature(
            "G1", f"{variable}_lag_{lag_name}", B[variable].shift(periods),
            f"{variable}(t-{lag_name})", UNITS[variable]
        )

    add_feature(
        "G1", f"{variable}_chg_5min", B[variable].diff(1),
        f"{variable}(t) - {variable}(t-5min)", UNITS[variable]
    )
    add_feature(
        "G1", f"{variable}_chg_1h", B[variable].diff(H),
        f"{variable}(t) - {variable}(t-1h)", UNITS[variable]
    )
    add_feature(
        "G1", f"{variable}_chg_1d", B[variable].diff(D),
        f"{variable}(t) - {variable}(t-1d)", UNITS[variable]
    )

for col in P:
    add_feature(
        "G1", f"{col}_chg_1h", df[col].diff(H),
        f"{col}(t) - {col}(t-1h)", "m"
    )


# ---------------------------------------------------------------------
# 10. G2 - Rolling statistical features
# ---------------------------------------------------------------------

WINDOWS = {"15min": 3, "1h": H, "24h": D, "7d": W}

for variable in B.columns:
    for window_name, window_size in WINDOWS.items():
        rolling = B[variable].rolling(
            window=window_size,
            min_periods=window_size
        )

        add_feature(
            "G2", f"{variable}_mean_{window_name}", rolling.mean(),
            f"rolling mean of {variable} over {window_name}", UNITS[variable]
        )
        add_feature(
            "G2", f"{variable}_std_{window_name}", rolling.std(),
            f"rolling standard deviation of {variable} over {window_name}",
            UNITS[variable]
        )

        if window_name in ("1h", "24h"):
            add_feature(
                "G2", f"{variable}_min_{window_name}", rolling.min(),
                f"rolling minimum of {variable} over {window_name}", UNITS[variable]
            )
            add_feature(
                "G2", f"{variable}_max_{window_name}", rolling.max(),
                f"rolling maximum of {variable} over {window_name}", UNITS[variable]
            )

    add_feature(
        "G2", f"{variable}_q05_24h",
        B[variable].rolling(D, min_periods=D).quantile(0.05),
        f"5th percentile of {variable} over the previous 24h", UNITS[variable]
    )

for col in P:
    add_feature(
        "G2", f"{col}_std_1h", df[col].rolling(H, min_periods=H).std(),
        f"rolling standard deviation of {col} over 1h", "m"
    )
    add_feature(
        "G2", f"{col}_minus_mean_24h",
        df[col] - df[col].rolling(D, min_periods=D).mean(),
        f"{col} - its rolling 24h mean", "m"
    )


# ---------------------------------------------------------------------
# 11. G6 - Completed-night (02:00-04:00) features
# ---------------------------------------------------------------------

is_night = (idx.hour >= 2) & (idx.hour < 4)
night_date = idx.normalize()

for variable in ["inflow", "pump", "demand", "pump_minus_demand"]:
    nightly = B.loc[is_night, variable].groupby(night_date[is_night]).agg(
        ["mean", "min"]
    )

    nightly["vs_week"] = (
        nightly["mean"]
        - nightly["mean"].shift(1).rolling(7, min_periods=3).median()
    )
    nightly["chg_1d"] = nightly["mean"].diff(1)

    # These values become available only after the 02:00-04:00 window ends.
    nightly.index = nightly.index + pd.Timedelta(hours=4)
    night_features = nightly.reindex(idx, method="ffill")

    add_feature(
        "G6", f"night_{variable}_mean", night_features["mean"],
        f"mean {variable} during the most recently completed 02:00-04:00 window",
        UNITS[variable]
    )
    add_feature(
        "G6", f"night_{variable}_min", night_features["min"],
        f"minimum {variable} during the most recently completed 02:00-04:00 window",
        UNITS[variable]
    )
    add_feature(
        "G6", f"night_{variable}_vs_week", night_features["vs_week"],
        f"night mean minus median of previous nights for {variable}",
        UNITS[variable]
    )
    add_feature(
        "G6", f"night_{variable}_chg_1d", night_features["chg_1d"],
        f"change in nightly mean of {variable} from previous night",
        UNITS[variable]
    )


# ---------------------------------------------------------------------
# 12. G7 - Exponentially weighted trend features
# ---------------------------------------------------------------------

for variable in ["inflow", "pump", "demand", "pump_minus_demand", "p_mean", "p_min"]:
    short_ewm = B[variable].ewm(span=D, adjust=False).mean()
    long_ewm = B[variable].ewm(span=W, adjust=False).mean()

    add_feature(
        "G7", f"{variable}_ewm_gap", short_ewm - long_ewm,
        f"1-day EWM minus 7-day EWM of {variable}", UNITS[variable]
    )

    mean_24h = B[variable].rolling(D, min_periods=D).mean()
    add_feature(
        "G7", f"{variable}_mean24h_chg_1d", mean_24h - mean_24h.shift(D),
        f"24h mean of {variable} minus the 24h mean one day earlier",
        UNITS[variable]
    )


# ---------------------------------------------------------------------
# 13. G8 - Reference-profile, pressure-residual and PCA features
# ---------------------------------------------------------------------

# 13.1 Daily reference profile.
# Reference medians are calculated using training rows only.
slot = (idx.hour * 12 + idx.minute // 5) + 288 * (idx.dayofweek >= 5)

for variable in ["inflow", "pump", "demand", "p_mean", "p_min"]:
    reference_profile = B.loc[train_mask, variable].groupby(
        slot[train_mask]
    ).median()

    profile_values = reference_profile.reindex(slot).to_numpy()
    residual = B[variable] - profile_values

    add_feature(
        "G8", f"{variable}_vs_profile", residual,
        f"{variable} minus training-period median for the same 5-minute time slot",
        UNITS[variable]
    )
    add_feature(
        "G8", f"{variable}_vs_profile_mean_24h",
        residual.rolling(D, min_periods=D).mean(),
        f"24h rolling mean of {variable} profile residual", UNITS[variable]
    )


# 13.2 Pressure residual features.
# A linear model predicts pressure from flow readings and squared flow readings.
# It is fitted on the training period only.
Q = pd.concat([df[FL], df[FL].pow(2).add_suffix("_sq")], axis=1)

if Q.isna().any().any() or df[P].isna().any().any():
    raise ValueError(
        "Missing values exist in flow or pressure inputs. Resolve them before "
        "fitting the pressure-residual feature model."
    )

flow_pressure_model = LinearRegression()
flow_pressure_model.fit(
    Q.loc[train_mask].to_numpy(dtype=float),
    df.loc[train_mask, P].to_numpy(dtype=float)
)

predicted_pressure = flow_pressure_model.predict(Q.to_numpy(dtype=float))
pressure_residuals = pd.DataFrame(
    df[P].to_numpy(dtype=float) - predicted_pressure,
    index=idx,
    columns=P
)

add_feature(
    "G8", "pressure_residual_mean",
    pressure_residuals.mean(axis=1),
    "mean residual across pressure sensors after flow-based pressure prediction",
    "m"
)
add_feature(
    "G8", "pressure_residual_std",
    pressure_residuals.std(axis=1),
    "standard deviation of flow-based pressure prediction residuals",
    "m"
)
add_feature(
    "G8", "pressure_residual_abs_mean",
    pressure_residuals.abs().mean(axis=1),
    "mean absolute flow-based pressure prediction residual",
    "m"
)


# 13.3 PCA reconstruction error on standardized pressure readings.
# Both scaler and PCA are fitted on training-period rows only.
pressure_scaler = StandardScaler()
pressure_scaler.fit(df.loc[train_mask, P])

train_pressure_scaled = pressure_scaler.transform(df.loc[train_mask, P])
all_pressure_scaled = pressure_scaler.transform(df[P])

pca = PCA(n_components=0.95)
pca.fit(train_pressure_scaled)

reconstructed = pca.inverse_transform(pca.transform(all_pressure_scaled))
reconstruction_error = np.mean(
    (all_pressure_scaled - reconstructed) ** 2,
    axis=1
)
reconstruction_error = pd.Series(reconstruction_error, index=idx)

add_feature(
    "G8", "pca_reconstruction_error", reconstruction_error,
    f"PCA reconstruction MSE using {pca.n_components_} components (95% variance)",
    "-"
)
add_feature(
    "G8", "pca_reconstruction_error_mean_24h",
    reconstruction_error.rolling(D, min_periods=D).mean(),
    "24h rolling mean of PCA reconstruction error",
    "-"
)

print(f"PCA components retained: {pca.n_components_}")


# ---------------------------------------------------------------------
# 14. Build the complete engineered dataset (NO train/val/test split here)
# ---------------------------------------------------------------------

X = pd.DataFrame(FEATURES, index=idx)
y = df[TARGET].rename(TARGET)

feature_dictionary = pd.DataFrame(FEATURE_DICTIONARY)

print("\nFeature count by group:")
print(feature_dictionary.groupby("group").size())
print("Total generated features:", X.shape[1])

# Remove only the initial warm-up period caused by lag/rolling windows.
# Do not silently delete rows with missing values later in the time series.
complete_rows = X.notna().all(axis=1)
if not complete_rows.any():
    raise ValueError("No timestamp has a complete feature vector.")

first_complete_timestamp = complete_rows[complete_rows].index[0]
warmup_mask = X.index < first_complete_timestamp

X = X.loc[~warmup_mask]
y = y.loc[~warmup_mask]

if X.isna().any().any():
    missing_by_column = X.isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0].sort_values(ascending=False)
    raise ValueError(
        "Missing feature values remain after the warm-up period. "
        "Investigate these columns rather than silently dropping rows:\n"
        f"{missing_by_column.head(20)}"
    )

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Infinite values found in engineered features.")

if y.isna().any():
    raise ValueError("Missing target values remain after warm-up removal.")

# Keep timestamps and target in one complete output file.
engineered_dataset = X.copy()
engineered_dataset[TARGET] = y
engineered_dataset.index.name = "Timestamp"

output_csv = OUT_DIR / "engineered_dataset.csv"
engineered_dataset.to_csv(output_csv, index=True)

feature_dictionary.to_csv(
    OUT_DIR / "feature_dictionary.csv",
    index=False
)

# Save fitted transformations needed to reproduce the feature-generation step.
joblib.dump(
    {
        "flow_pressure_model": flow_pressure_model,
        "pressure_scaler": pressure_scaler,
        "pca": pca,
        "pump_threshold": pump_threshold,
        "fit_end": FIT_END,
        "warmup_start": first_complete_timestamp,
        "warmup_rows_removed": int(warmup_mask.sum()),
        "feature_columns": X.columns.tolist(),
    },
    OUT_DIR / "fe_fitted_objects.joblib"
)

print("\nFeature engineering completed.")
print("Output:", output_csv.resolve())
print("Final dataset shape:", engineered_dataset.shape)
print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)
print("Warm-up rows removed:", int(warmup_mask.sum()))
print("Saved feature dictionary and fitted feature-generation objects.")
