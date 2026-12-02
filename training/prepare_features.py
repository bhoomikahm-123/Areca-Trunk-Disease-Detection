
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS
# ============================================================

FEATURE_DIR = os.path.join("dataset", "features")
OUTPUT_DIR = os.path.join("dataset", "prepared")
SCALER_DIR = os.path.join("models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SCALER_DIR, exist_ok=True)


TRAIN_FILE = os.path.join(FEATURE_DIR, "train_features.csv")
VAL_FILE = os.path.join(FEATURE_DIR, "validation_features.csv")
TEST_FILE = os.path.join(FEATURE_DIR, "test_features.csv")


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING FEATURE DATASETS")
print("=" * 70)

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
test_df = pd.read_csv(TEST_FILE)

print(f"Train      : {train_df.shape}")
print(f"Validation : {val_df.shape}")
print(f"Test       : {test_df.shape}")


# ============================================================
# IDENTIFY COLUMNS
# ============================================================

metadata_columns = [
    "image_name",
    "label",
    "class_name"
]

feature_columns = [
    col for col in train_df.columns
    if col not in metadata_columns
]

print("\nFeature information:")
print(f"Total ML features : {len(feature_columns)}")

if len(feature_columns) != 2064:
    raise ValueError(
        f"Expected 2064 ML features, but found {len(feature_columns)}"
    )


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\nChecking missing values...")

train_missing = train_df[feature_columns].isnull().sum().sum()
val_missing = val_df[feature_columns].isnull().sum().sum()
test_missing = test_df[feature_columns].isnull().sum().sum()

print(f"Train missing values      : {train_missing}")
print(f"Validation missing values : {val_missing}")
print(f"Test missing values       : {test_missing}")

if train_missing > 0 or val_missing > 0 or test_missing > 0:
    raise ValueError("Missing values detected in feature data.")


# ============================================================
# EXTRACT X AND Y
# ============================================================

X_train = train_df[feature_columns].values.astype(np.float32)
X_val = val_df[feature_columns].values.astype(np.float32)
X_test = test_df[feature_columns].values.astype(np.float32)

y_train = train_df["label"].values
y_val = val_df["label"].values
y_test = test_df["label"].values


print("\nOriginal feature shapes:")
print(f"X_train : {X_train.shape}")
print(f"X_val   : {X_val.shape}")
print(f"X_test  : {X_test.shape}")


# ============================================================
# FEATURE SCALING
# ============================================================

print("\n" + "=" * 70)
print("SCALING FEATURES")
print("=" * 70)

print("\nFitting StandardScaler ONLY on training data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

print("Applying the same scaler to validation data...")
X_val_scaled = scaler.transform(X_val)

print("Applying the same scaler to test data...")
X_test_scaled = scaler.transform(X_test)


# ============================================================
# SAVE SCALER
# ============================================================

scaler_path = os.path.join(
    SCALER_DIR,
    "feature_scaler.pkl"
)

joblib.dump(scaler, scaler_path)

print(f"\nScaler saved to:")
print(scaler_path)


# ============================================================
# SAVE PREPARED DATA
# ============================================================

train_output = os.path.join(
    OUTPUT_DIR,
    "train_prepared.npz"
)

val_output = os.path.join(
    OUTPUT_DIR,
    "validation_prepared.npz"
)

test_output = os.path.join(
    OUTPUT_DIR,
    "test_prepared.npz"
)


np.savez_compressed(
    train_output,
    X=X_train_scaled,
    y=y_train
)

np.savez_compressed(
    val_output,
    X=X_val_scaled,
    y=y_val
)

np.savez_compressed(
    test_output,
    X=X_test_scaled,
    y=y_test
)


# ============================================================
# SAVE CLASS INFORMATION
# ============================================================

class_names = (
    train_df[["label", "class_name"]]
    .drop_duplicates()
    .sort_values("label")
)

class_names_path = os.path.join(
    SCALER_DIR,
    "class_names.csv"
)

class_names.to_csv(
    class_names_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE PREPARATION COMPLETE")
print("=" * 70)

print("\nPrepared datasets:")

print(f"Train      : {train_output}")
print(f"Validation : {val_output}")
print(f"Test       : {test_output}")

print("\nShapes after scaling:")
print(f"X_train : {X_train_scaled.shape}")
print(f"X_val   : {X_val_scaled.shape}")
print(f"X_test  : {X_test_scaled.shape}")

print("\nClass mapping:")
print(class_names.to_string(index=False))

print("\nSaved files:")
print(f"Scaler       : {scaler_path}")
print(f"Class names  : {class_names_path}")

print("\n" + "=" * 70)
print("READY FOR MODEL TRAINING")
print("=" * 70)

