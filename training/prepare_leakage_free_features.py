
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_DIR = "dataset/features"
PREPARED_DIR = "dataset/prepared_leakage_free"
MODEL_DIR = "models"

os.makedirs(PREPARED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# FILE PATHS
# ============================================================

TRAIN_FILE = os.path.join(
    FEATURE_DIR,
    "train_features.csv"
)

VAL_FILE = os.path.join(
    FEATURE_DIR,
    "validation_features.csv"
)

TEST_FILE = os.path.join(
    FEATURE_DIR,
    "test_features.csv"
)


# ============================================================
# OUTPUT PATHS
# ============================================================

TRAIN_OUTPUT = os.path.join(
    PREPARED_DIR,
    "train_prepared.npz"
)

VAL_OUTPUT = os.path.join(
    PREPARED_DIR,
    "validation_prepared.npz"
)

TEST_OUTPUT = os.path.join(
    PREPARED_DIR,
    "test_prepared.npz"
)

IMAGE_SCALER_OUTPUT = os.path.join(
    MODEL_DIR,
    "leakage_free_image_scaler.pkl"
)

ENVIRONMENT_SCALER_OUTPUT = os.path.join(
    MODEL_DIR,
    "leakage_free_environment_scaler.pkl"
)

CLASS_NAMES_OUTPUT = os.path.join(
    MODEL_DIR,
    "leakage_free_class_names.csv"
)


# ============================================================
# EXPECTED FEATURE COUNTS
# ============================================================

RESNET_FEATURE_COUNT = 2048
HANDCRAFTED_FEATURE_COUNT = 13
IMAGE_FEATURE_COUNT = 2061
ENVIRONMENTAL_FEATURE_COUNT = 3


# ============================================================
# FEATURE NAMES
# ============================================================

HANDCRAFTED_COLUMNS = [
    "mean_r",
    "mean_g",
    "mean_b",
    "mean_h",
    "mean_s",
    "mean_v",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "glcm_asm",
    "entropy"
]

ENVIRONMENTAL_COLUMNS = [
    "temperature",
    "humidity",
    "rainfall"
]

METADATA_COLUMNS = [
    "image_name",
    "label",
    "class_name"
]


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("LEAKAGE-FREE MULTIMODAL FEATURE PREPARATION")
print("=" * 70)

print()
print("Feature directory:")
print(FEATURE_DIR)

print()
print("Prepared output directory:")
print(PREPARED_DIR)


# ============================================================
# CHECK INPUT FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING INPUT FEATURE FILES")
print("=" * 70)

for file_path in [
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE
]:

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Required feature file not found:\n"
            f"{file_path}"
        )

    print(
        f"FOUND: {file_path}"
    )


# ============================================================
# LOAD DATA
# ============================================================

print()
print("=" * 70)
print("LOADING FEATURE DATASETS")
print("=" * 70)

train_df = pd.read_csv(
    TRAIN_FILE
)

val_df = pd.read_csv(
    VAL_FILE
)

test_df = pd.read_csv(
    TEST_FILE
)

print()
print(
    f"Train      : {train_df.shape}"
)

print(
    f"Validation : {val_df.shape}"
)

print(
    f"Test       : {test_df.shape}"
)


# ============================================================
# EXPECTED ROW COUNTS
# ============================================================

EXPECTED_TRAIN_ROWS = 2123
EXPECTED_VAL_ROWS = 205
EXPECTED_TEST_ROWS = 212

print()
print("=" * 70)
print("CHECKING DATASET SIZES")
print("=" * 70)

if len(train_df) != EXPECTED_TRAIN_ROWS:

    raise ValueError(
        f"Expected {EXPECTED_TRAIN_ROWS} training rows, "
        f"found {len(train_df)}"
    )

if len(val_df) != EXPECTED_VAL_ROWS:

    raise ValueError(
        f"Expected {EXPECTED_VAL_ROWS} validation rows, "
        f"found {len(val_df)}"
    )

if len(test_df) != EXPECTED_TEST_ROWS:

    raise ValueError(
        f"Expected {EXPECTED_TEST_ROWS} test rows, "
        f"found {len(test_df)}"
    )

print(
    "Train rows      : PASSED"
)

print(
    "Validation rows : PASSED"
)

print(
    "Test rows       : PASSED"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

print()
print("=" * 70)
print("CHECKING FEATURE SCHEMA")
print("=" * 70)


def check_required_columns(
    dataframe,
    dataset_name
):

    required_columns = (
        METADATA_COLUMNS
        + ENVIRONMENTAL_COLUMNS
        + HANDCRAFTED_COLUMNS
    )

    # Add ResNet columns
    required_columns += [
        f"resnet_{i}"
        for i in range(
            1,
            RESNET_FEATURE_COUNT + 1
        )
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{dataset_name} is missing "
            f"{len(missing_columns)} columns.\n"
            f"Examples: {missing_columns[:20]}"
        )

    print(
        f"{dataset_name} schema: PASSED"
    )


check_required_columns(
    train_df,
    "Train"
)

check_required_columns(
    val_df,
    "Validation"
)

check_required_columns(
    test_df,
    "Test"
)


# ============================================================
# IDENTIFY RESNET FEATURES
# ============================================================

resnet_columns = [
    f"resnet_{i}"
    for i in range(
        1,
        RESNET_FEATURE_COUNT + 1
    )
]


# ============================================================
# CHECK RESNET FEATURE COUNT
# ============================================================

print()
print("=" * 70)
print("CHECKING RESNET50 FEATURES")
print("=" * 70)

if len(resnet_columns) != RESNET_FEATURE_COUNT:

    raise ValueError(
        "Incorrect ResNet50 feature definition."
    )

print(
    f"ResNet50 features: "
    f"{len(resnet_columns)}"
)

print(
    "ResNet50 feature count: PASSED"
)


# ============================================================
# CHECK HANDCRAFTED FEATURES
# ============================================================

print()
print("=" * 70)
print("CHECKING HANDCRAFTED FEATURES")
print("=" * 70)

print(
    f"Handcrafted features: "
    f"{len(HANDCRAFTED_COLUMNS)}"
)

if len(HANDCRAFTED_COLUMNS) != (
    HANDCRAFTED_FEATURE_COUNT
):

    raise ValueError(
        "Incorrect handcrafted feature definition."
    )

print(
    "Handcrafted feature count: PASSED"
)


# ============================================================
# CHECK ENVIRONMENTAL FEATURES
# ============================================================

print()
print("=" * 70)
print("CHECKING ENVIRONMENTAL FEATURES")
print("=" * 70)

print(
    "Environmental features:"
)

for column in ENVIRONMENTAL_COLUMNS:

    print(
        f"  - {column}"
    )

if len(ENVIRONMENTAL_COLUMNS) != (
    ENVIRONMENTAL_FEATURE_COUNT
):

    raise ValueError(
        "Incorrect environmental feature definition."
    )

print(
    "Environmental feature count: PASSED"
)


# ============================================================
# CHECK TOTAL ML FEATURES
# ============================================================

expected_image_features = (
    RESNET_FEATURE_COUNT
    + HANDCRAFTED_FEATURE_COUNT
)

expected_total_features = (
    expected_image_features
    + ENVIRONMENTAL_FEATURE_COUNT
)

print()
print("=" * 70)
print("FEATURE ARCHITECTURE")
print("=" * 70)

print(
    f"ResNet50             : "
    f"{RESNET_FEATURE_COUNT}"
)

print(
    f"Handcrafted          : "
    f"{HANDCRAFTED_FEATURE_COUNT}"
)

print(
    f"Image branch         : "
    f"{expected_image_features}"
)

print(
    f"Environmental branch : "
    f"{ENVIRONMENTAL_FEATURE_COUNT}"
)

print(
    f"Total ML features    : "
    f"{expected_total_features}"
)


# ============================================================
# CHECK ALL CSV COLUMN COUNTS
# ============================================================

expected_csv_columns = (
    expected_total_features
    + len(METADATA_COLUMNS)
)

print()
print(
    f"Expected CSV columns: "
    f"{expected_csv_columns}"
)

for name, dataframe in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    if len(dataframe.columns) != (
        expected_csv_columns
    ):

        raise ValueError(
            f"{name}: Expected "
            f"{expected_csv_columns} columns, "
            f"found {len(dataframe.columns)}"
        )

print(
    "CSV column count: PASSED"
)


# ============================================================
# CHECK FEATURE ORDER
# ============================================================

print()
print("=" * 70)
print("CHECKING FEATURE ORDER")
print("=" * 70)

expected_feature_columns = (
    resnet_columns
    + HANDCRAFTED_COLUMNS
    + ENVIRONMENTAL_COLUMNS
)


for name, dataframe in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    actual_feature_columns = [
        column
        for column in dataframe.columns
        if column not in METADATA_COLUMNS
    ]

    if actual_feature_columns != (
        expected_feature_columns
    ):

        raise ValueError(
            f"{name}: Feature column order "
            "does not match expected order."
        )

print(
    "Train / Validation / Test "
    "feature order: PASSED"
)


# ============================================================
# CHECK IMAGE NAME UNIQUENESS
# ============================================================

print()
print("=" * 70)
print("CHECKING IMAGE NAME UNIQUENESS")
print("=" * 70)

for name, dataframe in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    duplicate_count = (
        dataframe["image_name"]
        .duplicated()
        .sum()
    )

    print(
        f"{name} duplicate image names: "
        f"{duplicate_count}"
    )

    if duplicate_count > 0:

        raise ValueError(
            f"{name} contains duplicate image names."
        )

print(
    "Image-name uniqueness: PASSED"
)


# ============================================================
# CHECK SPLIT OVERLAP
# ============================================================

print()
print("=" * 70)
print("CHECKING TRAIN / VALIDATION / TEST OVERLAP")
print("=" * 70)

train_names = set(
    train_df["image_name"]
)

val_names = set(
    val_df["image_name"]
)

test_names = set(
    test_df["image_name"]
)

train_val_overlap = (
    train_names & val_names
)

train_test_overlap = (
    train_names & test_names
)

val_test_overlap = (
    val_names & test_names
)

print(
    f"Train ↔ Validation : "
    f"{len(train_val_overlap)}"
)

print(
    f"Train ↔ Test       : "
    f"{len(train_test_overlap)}"
)

print(
    f"Validation ↔ Test  : "
    f"{len(val_test_overlap)}"
)

if (
    train_val_overlap
    or train_test_overlap
    or val_test_overlap
):

    raise ValueError(
        "Image overlap detected between "
        "dataset splits."
    )

print(
    "Dataset split overlap: PASSED"
)


# ============================================================
# CHECK LABELS
# ============================================================

print()
print("=" * 70)
print("CHECKING LABELS")
print("=" * 70)

expected_labels = {
    0,
    1,
    2
}

for name, dataframe in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    actual_labels = set(
        dataframe["label"].unique()
    )

    print(
        f"{name} labels: "
        f"{sorted(actual_labels)}"
    )

    if not actual_labels.issubset(
        expected_labels
    ):

        raise ValueError(
            f"{name} contains invalid labels."
        )

print(
    "Label validation: PASSED"
)


# ============================================================
# CHECK CLASS NAMES
# ============================================================

expected_class_names = {
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
}

for name, dataframe in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    actual_classes = set(
        dataframe["class_name"].unique()
    )

    if not actual_classes.issubset(
        expected_class_names
    ):

        raise ValueError(
            f"{name} contains invalid class names."
        )

print(
    "Class-name validation: PASSED"
)


# ============================================================
# EXTRACT IMAGE FEATURES
# ============================================================

print()
print("=" * 70)
print("EXTRACTING IMAGE FEATURES")
print("=" * 70)

X_image_train = train_df[
    resnet_columns + HANDCRAFTED_COLUMNS
].values.astype(
    np.float32
)

X_image_val = val_df[
    resnet_columns + HANDCRAFTED_COLUMNS
].values.astype(
    np.float32
)

X_image_test = test_df[
    resnet_columns + HANDCRAFTED_COLUMNS
].values.astype(
    np.float32
)


# ============================================================
# EXTRACT ENVIRONMENTAL FEATURES
# ============================================================

print()
print("=" * 70)
print("EXTRACTING ENVIRONMENTAL FEATURES")
print("=" * 70)

X_environment_train = train_df[
    ENVIRONMENTAL_COLUMNS
].values.astype(
    np.float32
)

X_environment_val = val_df[
    ENVIRONMENTAL_COLUMNS
].values.astype(
    np.float32
)

X_environment_test = test_df[
    ENVIRONMENTAL_COLUMNS
].values.astype(
    np.float32
)


# ============================================================
# EXTRACT LABELS
# ============================================================

y_train = train_df[
    "label"
].values.astype(
    np.int32
)

y_val = val_df[
    "label"
].values.astype(
    np.int32
)

y_test = test_df[
    "label"
].values.astype(
    np.int32
)


# ============================================================
# CHECK ORIGINAL SHAPES
# ============================================================

print()
print("=" * 70)
print("ORIGINAL FEATURE SHAPES")
print("=" * 70)

print(
    "Image train       :",
    X_image_train.shape
)

print(
    "Image validation  :",
    X_image_val.shape
)

print(
    "Image test        :",
    X_image_test.shape
)

print(
    "Environment train :",
    X_environment_train.shape
)

print(
    "Environment val   :",
    X_environment_val.shape
)

print(
    "Environment test  :",
    X_environment_test.shape
)

print(
    "y_train           :",
    y_train.shape
)

print(
    "y_val             :",
    y_val.shape
)

print(
    "y_test            :",
    y_test.shape
)


# ============================================================
# VERIFY FEATURE SHAPES
# ============================================================

if X_image_train.shape[1] != (
    IMAGE_FEATURE_COUNT
):

    raise ValueError(
        f"Expected {IMAGE_FEATURE_COUNT} "
        "image features."
    )

if X_image_val.shape[1] != (
    IMAGE_FEATURE_COUNT
):

    raise ValueError(
        f"Validation image feature count "
        f"is {X_image_val.shape[1]}."
    )

if X_image_test.shape[1] != (
    IMAGE_FEATURE_COUNT
):

    raise ValueError(
        f"Test image feature count "
        f"is {X_image_test.shape[1]}."
    )

if X_environment_train.shape[1] != (
    ENVIRONMENTAL_FEATURE_COUNT
):

    raise ValueError(
        "Incorrect training environmental "
        "feature count."
    )

if X_environment_val.shape[1] != (
    ENVIRONMENTAL_FEATURE_COUNT
):

    raise ValueError(
        "Incorrect validation environmental "
        "feature count."
    )

if X_environment_test.shape[1] != (
    ENVIRONMENTAL_FEATURE_COUNT
):

    raise ValueError(
        "Incorrect test environmental "
        "feature count."
    )

print()
print(
    "Feature dimensions: PASSED"
)


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print()
print("=" * 70)
print("CHECKING MISSING VALUES")
print("=" * 70)

print(
    "Train image missing values      :",
    np.isnan(X_image_train).sum()
)

print(
    "Validation image missing values :",
    np.isnan(X_image_val).sum()
)

print(
    "Test image missing values       :",
    np.isnan(X_image_test).sum()
)

print(
    "Train environmental missing     :",
    np.isnan(X_environment_train).sum()
)

print(
    "Validation environmental missing:",
    np.isnan(X_environment_val).sum()
)

print(
    "Test environmental missing      :",
    np.isnan(X_environment_test).sum()
)


if (
    np.isnan(X_image_train).any()
    or np.isnan(X_image_val).any()
    or np.isnan(X_image_test).any()
    or np.isnan(X_environment_train).any()
    or np.isnan(X_environment_val).any()
    or np.isnan(X_environment_test).any()
):

    raise ValueError(
        "Missing values detected."
    )

print(
    "Missing-value check: PASSED"
)


# ============================================================
# CHECK INFINITE VALUES
# ============================================================

print()
print("=" * 70)
print("CHECKING INFINITE VALUES")
print("=" * 70)

all_feature_arrays = [
    X_image_train,
    X_image_val,
    X_image_test,
    X_environment_train,
    X_environment_val,
    X_environment_test
]

for array in all_feature_arrays:

    if not np.isfinite(array).all():

        raise ValueError(
            "Infinite or non-finite values detected."
        )

print(
    "Finite-value check: PASSED"
)


# ============================================================
# ENVIRONMENTAL DATA SUMMARY
# ============================================================

print()
print("=" * 70)
print("ENVIRONMENTAL DATA SUMMARY")
print("=" * 70)

print()
print("Training environmental data:")

print(
    pd.DataFrame(
        X_environment_train,
        columns=ENVIRONMENTAL_COLUMNS
    ).describe().to_string()
)


# ============================================================
# SCALE IMAGE FEATURES
# ============================================================

print()
print("=" * 70)
print("SCALING IMAGE FEATURES")
print("=" * 70)

print()
print(
    "Fitting image StandardScaler "
    "ONLY on training image features..."
)

image_scaler = StandardScaler()

X_image_train_scaled = (
    image_scaler.fit_transform(
        X_image_train
    ).astype(np.float32)
)

print(
    "Applying image scaler to validation..."
)

X_image_val_scaled = (
    image_scaler.transform(
        X_image_val
    ).astype(np.float32)
)

print(
    "Applying image scaler to test..."
)

X_image_test_scaled = (
    image_scaler.transform(
        X_image_test
    ).astype(np.float32)
)


# ============================================================
# SCALE ENVIRONMENTAL FEATURES
# ============================================================

print()
print("=" * 70)
print("SCALING ENVIRONMENTAL FEATURES")
print("=" * 70)

print()
print(
    "Fitting environmental StandardScaler "
    "ONLY on training environmental features..."
)

environment_scaler = StandardScaler()

X_environment_train_scaled = (
    environment_scaler.fit_transform(
        X_environment_train
    ).astype(np.float32)
)

print(
    "Applying environmental scaler "
    "to validation..."
)

X_environment_val_scaled = (
    environment_scaler.transform(
        X_environment_val
    ).astype(np.float32)
)

print(
    "Applying environmental scaler "
    "to test..."
)

X_environment_test_scaled = (
    environment_scaler.transform(
        X_environment_test
    ).astype(np.float32)
)


# ============================================================
# SAVE IMAGE SCALER
# ============================================================

joblib.dump(
    image_scaler,
    IMAGE_SCALER_OUTPUT
)

print()
print(
    "Image scaler saved:"
)

print(
    IMAGE_SCALER_OUTPUT
)


# ============================================================
# SAVE ENVIRONMENTAL SCALER
# ============================================================

joblib.dump(
    environment_scaler,
    ENVIRONMENT_SCALER_OUTPUT
)

print()
print(
    "Environmental scaler saved:"
)

print(
    ENVIRONMENT_SCALER_OUTPUT
)


# ============================================================
# SAVE PREPARED DATASETS
# ============================================================

print()
print("=" * 70)
print("SAVING PREPARED MULTIMODAL DATASETS")
print("=" * 70)

np.savez_compressed(
    TRAIN_OUTPUT,
    X_image=X_image_train_scaled,
    X_environment=X_environment_train_scaled,
    y=y_train
)

np.savez_compressed(
    VAL_OUTPUT,
    X_image=X_image_val_scaled,
    X_environment=X_environment_val_scaled,
    y=y_val
)

np.savez_compressed(
    TEST_OUTPUT,
    X_image=X_image_test_scaled,
    X_environment=X_environment_test_scaled,
    y=y_test
)

print()
print(
    "Train prepared:"
)

print(
    TRAIN_OUTPUT
)

print()
print(
    "Validation prepared:"
)

print(
    VAL_OUTPUT
)

print()
print(
    "Test prepared:"
)

print(
    TEST_OUTPUT
)


# ============================================================
# CLASS MAPPING
# ============================================================

class_mapping = (
    train_df[
        ["label", "class_name"]
    ]
    .drop_duplicates()
    .sort_values("label")
)

class_mapping.to_csv(
    CLASS_NAMES_OUTPUT,
    index=False
)

print()
print(
    "Class mapping saved:"
)

print(
    CLASS_NAMES_OUTPUT
)


# ============================================================
# FINAL PREPARED SHAPES
# ============================================================

print()
print("=" * 70)
print("FINAL PREPARED DATASET VALIDATION")
print("=" * 70)

print()
print("Image branch:")
print(
    "Train      :",
    X_image_train_scaled.shape
)

print(
    "Validation :",
    X_image_val_scaled.shape
)

print(
    "Test       :",
    X_image_test_scaled.shape
)

print()
print("Environmental branch:")
print(
    "Train      :",
    X_environment_train_scaled.shape
)

print(
    "Validation :",
    X_environment_val_scaled.shape
)

print(
    "Test       :",
    X_environment_test_scaled.shape
)

print()
print("Labels:")
print(
    "Train      :",
    y_train.shape
)

print(
    "Validation :",
    y_val.shape
)

print(
    "Test       :",
    y_test.shape
)


# ============================================================
# VERIFY PREPARED SHAPES
# ============================================================

expected_train_image_shape = (
    EXPECTED_TRAIN_ROWS,
    IMAGE_FEATURE_COUNT
)

expected_val_image_shape = (
    EXPECTED_VAL_ROWS,
    IMAGE_FEATURE_COUNT
)

expected_test_image_shape = (
    EXPECTED_TEST_ROWS,
    IMAGE_FEATURE_COUNT
)

expected_train_environment_shape = (
    EXPECTED_TRAIN_ROWS,
    ENVIRONMENTAL_FEATURE_COUNT
)

expected_val_environment_shape = (
    EXPECTED_VAL_ROWS,
    ENVIRONMENTAL_FEATURE_COUNT
)

expected_test_environment_shape = (
    EXPECTED_TEST_ROWS,
    ENVIRONMENTAL_FEATURE_COUNT
)


if X_image_train_scaled.shape != (
    expected_train_image_shape
):

    raise ValueError(
        "Prepared training image shape is incorrect."
    )

if X_image_val_scaled.shape != (
    expected_val_image_shape
):

    raise ValueError(
        "Prepared validation image shape is incorrect."
    )

if X_image_test_scaled.shape != (
    expected_test_image_shape
):

    raise ValueError(
        "Prepared test image shape is incorrect."
    )

if X_environment_train_scaled.shape != (
    expected_train_environment_shape
):

    raise ValueError(
        "Prepared training environmental shape "
        "is incorrect."
    )

if X_environment_val_scaled.shape != (
    expected_val_environment_shape
):

    raise ValueError(
        "Prepared validation environmental shape "
        "is incorrect."
    )

if X_environment_test_scaled.shape != (
    expected_test_environment_shape
):

    raise ValueError(
        "Prepared test environmental shape "
        "is incorrect."
    )

print()
print(
    "Prepared dataset shapes: PASSED"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

print()
print("Train:")

print(
    train_df[
        "class_name"
    ].value_counts().sort_index()
)

print()
print("Validation:")

print(
    val_df[
        "class_name"
    ].value_counts().sort_index()
)

print()
print("Test:")

print(
    test_df[
        "class_name"
    ].value_counts().sort_index()
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("LEAKAGE-FREE MULTIMODAL FEATURE PREPARATION COMPLETE")
print("=" * 70)

print()

print("Dataset:")
print(
    "Train      : 2123"
)

print(
    "Validation : 205"
)

print(
    "Test       : 212"
)

print()

print("Feature architecture:")

print(
    "ResNet50             : 2048"
)

print(
    "Handcrafted          : 13"
)

print(
    "Image branch         : 2061"
)

print(
    "Environmental branch : 3"
)

print(
    "Total ML features    : 2064"
)

print()

print("Scaling:")

print(
    "Image scaler         : "
    "TRAIN ONLY"
)

print(
    "Environmental scaler : "
    "TRAIN ONLY"
)

print()

print("Prepared files:")

print(
    TRAIN_OUTPUT
)

print(
    VAL_OUTPUT
)

print(
    TEST_OUTPUT
)

print()

print("Scalers:")

print(
    IMAGE_SCALER_OUTPUT
)

print(
    ENVIRONMENT_SCALER_OUTPUT
)

print()

print("Class mapping:")

print(
    CLASS_NAMES_OUTPUT
)

print()

print(
    "Environmental data note:"
)

print(
    "Environmental values are synthetic and "
    "must be reported as synthetic."
)

print()

print("=" * 70)
print("READY FOR MULTIMODAL FUSION MODEL TRAINING")
print("=" * 70)

