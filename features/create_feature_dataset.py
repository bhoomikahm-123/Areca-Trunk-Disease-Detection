#create_feature_dataset.py
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from features.handcrafted_features import (
    extract_handcrafted_features
)

from features.resnet50_features import (
    create_resnet50,
    extract_features
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset")

LEAKAGE_FREE_PATH = (
    DATASET_PATH / "leakage_free"
)

ENVIRONMENTAL_CSV = (
    DATASET_PATH
    / "environmental"
    / "environmental_data.csv"
)

OUTPUT_PATH = (
    DATASET_PATH / "features"
)

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]

CLASS_LABELS = {
    "Healthy": 0,
    "Stem_Bleeding": 1,
    "Stem_Cracking": 2
}

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# Expected feature sizes
RESNET_FEATURE_COUNT = 2048
HANDCRAFTED_FEATURE_COUNT = 13
IMAGE_FEATURE_COUNT = 2061
ENVIRONMENTAL_FEATURE_COUNT = 3


# ============================================================
# FIND IMAGES
# ============================================================

def find_images(folder):

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    return sorted(
        [
            file
            for file in folder.rglob("*")
            if (
                file.is_file()
                and file.suffix.lower()
                in VALID_EXTENSIONS
            )
        ]
    )


# ============================================================
# LOAD ENVIRONMENTAL DATA
# ============================================================

def load_environmental_data():

    print("\n")
    print("=" * 70)
    print("LOADING ENVIRONMENTAL DATA")
    print("=" * 70)

    if not ENVIRONMENTAL_CSV.exists():

        raise FileNotFoundError(
            "Environmental CSV not found:\n"
            f"{ENVIRONMENTAL_CSV}"
        )

    dataframe = pd.read_csv(
        ENVIRONMENTAL_CSV
    )

    required_columns = [
        "image_name",
        "temperature",
        "humidity",
        "rainfall"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing environmental columns: "
            + ", ".join(missing_columns)
        )

    # --------------------------------------------------------
    # Convert environmental columns to numeric
    # --------------------------------------------------------

    environmental_columns = [
        "temperature",
        "humidity",
        "rainfall"
    ]

    dataframe[
        environmental_columns
    ] = dataframe[
        environmental_columns
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # --------------------------------------------------------
    # Check missing / invalid values
    # --------------------------------------------------------

    if dataframe[
        environmental_columns
    ].isna().any().any():

        raise ValueError(
            "Environmental dataset contains "
            "missing or invalid values."
        )

    # --------------------------------------------------------
    # Check duplicate image names
    # --------------------------------------------------------

    if dataframe[
        "image_name"
    ].duplicated().any():

        duplicates = dataframe[
            dataframe["image_name"].duplicated(
                keep=False
            )
        ]["image_name"].tolist()

        raise ValueError(
            "Duplicate image names found in "
            "environmental dataset.\n"
            f"Examples: {duplicates[:10]}"
        )

    # --------------------------------------------------------
    # Create dictionary for fast lookup
    # --------------------------------------------------------

    environmental_lookup = (
        dataframe
        .set_index("image_name")
        .to_dict("index")
    )

    print(
        f"Environmental records: "
        f"{len(dataframe)}"
    )

    return dataframe, environmental_lookup


# ============================================================
# CREATE ONE SPLIT
# ============================================================

def create_split_features(
    split_name,
    model,
    environmental_lookup
):

    print("\n")
    print("=" * 70)
    print(
        f"CREATING {split_name.upper()} FEATURE DATASET"
    )
    print("=" * 70)

    records = []

    total_images = 0

    # --------------------------------------------------------
    # Process each class
    # --------------------------------------------------------

    for class_name in CLASS_NAMES:

        class_folder = (
            LEAKAGE_FREE_PATH
            / split_name
            / class_name
        )

        images = find_images(
            class_folder
        )

        print(
            f"\n{class_name}: "
            f"{len(images)} images"
        )

        # ----------------------------------------------------
        # Process images
        # ----------------------------------------------------

        for image_path in images:

            total_images += 1

            image_name = image_path.name

            # =================================================
            # ENVIRONMENTAL DATA
            # =================================================

            if image_name not in environmental_lookup:

                raise ValueError(
                    "\nMissing environmental data!\n"
                    f"Image: {image_name}\n"
                    f"Split: {split_name}\n"
                    f"Class: {class_name}"
                )

            environmental_values = (
                environmental_lookup[
                    image_name
                ]
            )

            # ------------------------------------------------
            # Extract environmental features
            # ------------------------------------------------

            environmental_features = np.array(
                [
                    environmental_values[
                        "temperature"
                    ],

                    environmental_values[
                        "humidity"
                    ],

                    environmental_values[
                        "rainfall"
                    ]
                ],
                dtype=np.float32
            )

            if len(
                environmental_features
            ) != ENVIRONMENTAL_FEATURE_COUNT:

                raise ValueError(
                    "Unexpected environmental "
                    "feature size: "
                    f"{len(environmental_features)}"
                )

            # =================================================
            # RESNET50 FEATURES
            # =================================================

            resnet_features = extract_features(
                model,
                str(image_path)
            )

            resnet_features = np.asarray(
                resnet_features,
                dtype=np.float32
            )

            if len(
                resnet_features
            ) != RESNET_FEATURE_COUNT:

                raise ValueError(
                    "Unexpected ResNet50 feature size "
                    f"for {image_name}: "
                    f"{len(resnet_features)}"
                )

            # =================================================
            # HANDCRAFTED FEATURES
            # =================================================

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Could not read image: {image_path}"
                )

            image = cv2.resize(
                image,
                (224, 224)
            )

            handcrafted_features = (
                extract_handcrafted_features(
                    image
                )
            )

            handcrafted_features = np.asarray(
                handcrafted_features,
                dtype=np.float32
            )

            if len(
                handcrafted_features
            ) != HANDCRAFTED_FEATURE_COUNT:

                raise ValueError(
                    "Unexpected handcrafted feature "
                    f"size for {image_name}: "
                    f"{len(handcrafted_features)}"
                )

            # =================================================
            # IMAGE FEATURE BRANCH
            # =================================================
            #
            # ResNet50 = 2048
            # Handcrafted = 13
            #
            # Total image features = 2061
            #
            # Environmental features are NOT included here.
            # They remain a separate branch.
            # =================================================

            image_features = np.concatenate(
                [
                    resnet_features,
                    handcrafted_features
                ]
            )

            if len(
                image_features
            ) != IMAGE_FEATURE_COUNT:

                raise ValueError(
                    "Unexpected image feature size "
                    f"for {image_name}: "
                    f"{len(image_features)}"
                )

            # =================================================
            # CREATE RECORD
            # =================================================

            record = {}

            # ------------------------------------------------
            # ResNet50 features
            # ------------------------------------------------

            for index, value in enumerate(
                resnet_features
            ):

                record[
                    f"resnet_{index + 1}"
                ] = float(value)

            # ------------------------------------------------
            # Handcrafted features
            # ------------------------------------------------

            handcrafted_names = [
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

            for name, value in zip(
                handcrafted_names,
                handcrafted_features
            ):

                record[name] = float(
                    value
                )

            # ------------------------------------------------
            # Environmental features
            #
            # These remain separate columns.
            # The model will use them as a separate branch.
            # ------------------------------------------------

            record[
                "temperature"
            ] = float(
                environmental_values[
                    "temperature"
                ]
            )

            record[
                "humidity"
            ] = float(
                environmental_values[
                    "humidity"
                ]
            )

            record[
                "rainfall"
            ] = float(
                environmental_values[
                    "rainfall"
                ]
            )

            # ------------------------------------------------
            # Metadata
            # ------------------------------------------------

            record[
                "image_name"
            ] = image_name

            record[
                "label"
            ] = CLASS_LABELS[
                class_name
            ]

            record[
                "class_name"
            ] = class_name

            records.append(
                record
            )

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if total_images % 100 == 0:

                print(
                    f"Processed "
                    f"{total_images} images..."
                )

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    dataframe = pd.DataFrame(
        records
    )

    # ========================================================
    # FINAL SPLIT VALIDATION
    # ========================================================

    expected_rows = total_images

    if len(dataframe) != expected_rows:

        raise ValueError(
            f"Row count mismatch for {split_name}: "
            f"expected {expected_rows}, "
            f"got {len(dataframe)}"
        )

    # --------------------------------------------------------
    # Check missing values
    # --------------------------------------------------------

    if dataframe.isna().any().any():

        missing_columns = (
            dataframe.columns[
                dataframe.isna().any()
            ].tolist()
        )

        raise ValueError(
            f"Missing values found in "
            f"{split_name} dataset: "
            f"{missing_columns}"
        )

    # --------------------------------------------------------
    # Check environmental matching
    # --------------------------------------------------------

    matched_environmental = (
        dataframe[
            "image_name"
        ].isin(
            environmental_lookup.keys()
        ).sum()
    )

    if matched_environmental != len(
        dataframe
    ):

        raise ValueError(
            f"Environmental matching failed "
            f"for {split_name}: "
            f"{matched_environmental}/"
            f"{len(dataframe)} matched."
        )

    print("\n")
    print(
        f"{split_name.capitalize()} feature "
        "extraction complete."
    )

    print(
        f"Images processed: {len(dataframe)}"
    )

    print(
        f"CSV columns: {len(dataframe.columns)}"
    )

    print(
        "Image features: 2061"
    )

    print(
        "Environmental features: 3"
    )

    return dataframe


# ============================================================
# VALIDATE FINAL FEATURE DATASET
# ============================================================

def validate_feature_dataframe(
    dataframe,
    split_name
):

    print("\n")
    print(
        f"VALIDATING {split_name.upper()} DATASET"
    )
    print("-" * 70)

    # --------------------------------------------------------
    # Required metadata
    # --------------------------------------------------------

    required_metadata = [
        "image_name",
        "label",
        "class_name",
        "temperature",
        "humidity",
        "rainfall"
    ]

    for column in required_metadata:

        if column not in dataframe.columns:

            raise ValueError(
                f"Missing required column: "
                f"{column}"
            )

    # --------------------------------------------------------
    # Count ResNet features
    # --------------------------------------------------------

    resnet_columns = [
        column
        for column in dataframe.columns
        if column.startswith("resnet_")
    ]

    # --------------------------------------------------------
    # Handcrafted features
    # --------------------------------------------------------

    handcrafted_columns = [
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

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if len(resnet_columns) != 2048:

        raise ValueError(
            f"{split_name}: Expected 2048 "
            f"ResNet features, got "
            f"{len(resnet_columns)}"
        )

    missing_handcrafted = [
        column
        for column in handcrafted_columns
        if column not in dataframe.columns
    ]

    if missing_handcrafted:

        raise ValueError(
            f"{split_name}: Missing handcrafted "
            f"features: {missing_handcrafted}"
        )

    environmental_columns = [
        "temperature",
        "humidity",
        "rainfall"
    ]

    # --------------------------------------------------------
    # Print validation result
    # --------------------------------------------------------

    print(
        f"ResNet50 features       : "
        f"{len(resnet_columns)}"
    )

    print(
        f"Handcrafted features    : "
        f"{len(handcrafted_columns)}"
    )

    print(
        "Image features          : "
        f"{len(resnet_columns) + len(handcrafted_columns)}"
    )

    print(
        f"Environmental features  : "
        f"{len(environmental_columns)}"
    )

    print(
        f"Rows                    : "
        f"{len(dataframe)}"
    )

    print(
        f"Total CSV columns       : "
        f"{len(dataframe.columns)}"
    )

    # --------------------------------------------------------
    # Expected total columns
    #
    # 2048 ResNet
    # + 13 handcrafted
    # + 3 environmental
    # + 3 metadata
    # = 2067
    # --------------------------------------------------------

    expected_columns = (
        2048
        + 13
        + 3
        + 3
    )

    if len(
        dataframe.columns
    ) != expected_columns:

        raise ValueError(
            f"{split_name}: Expected "
            f"{expected_columns} CSV columns, "
            f"got {len(dataframe.columns)}"
        )

    print(
        "Validation: PASSED"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "ARECANUT AI - MULTIMODAL FEATURE DATASET"
    )
    print("=" * 70)

    print("\nDataset source:")
    print(
        LEAKAGE_FREE_PATH
    )

    # ========================================================
    # CHECK LEAKAGE-FREE DATASET
    # ========================================================

    if not LEAKAGE_FREE_PATH.exists():

        raise FileNotFoundError(
            "Leakage-free dataset not found:\n"
            f"{LEAKAGE_FREE_PATH}"
        )

    # ========================================================
    # LOAD ENVIRONMENTAL DATA
    # ========================================================

    environmental_data, environmental_lookup = (
        load_environmental_data()
    )

    # ========================================================
    # CREATE OUTPUT DIRECTORY
    # ========================================================

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # LOAD RESNET50
    # ========================================================

    print("\n")
    print("=" * 70)
    print("LOADING RESNET50 FEATURE EXTRACTOR")
    print("=" * 70)

    model = create_resnet50()

    # ========================================================
    # VALIDATE RESNET OUTPUT
    # ========================================================

    if model.output_shape[-1] != 2048:

        raise ValueError(
            "ResNet50 output dimension is not 2048."
        )

    print(
        "ResNet50 output features: 2048"
    )

    # ========================================================
    # PROCESS DATASET SPLITS
    # ========================================================

    split_names = [
        "train",
        "validation",
        "test"
    ]

    all_dataframes = {}

    for split_name in split_names:

        dataframe = create_split_features(
            split_name,
            model,
            environmental_lookup
        )

        # ----------------------------------------------------
        # Validate
        # ----------------------------------------------------

        validate_feature_dataframe(
            dataframe,
            split_name
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        output_file = (
            OUTPUT_PATH
            / f"{split_name}_features.csv"
        )

        dataframe.to_csv(
            output_file,
            index=False
        )

        all_dataframes[
            split_name
        ] = dataframe

        print("\nSaved:")
        print(
            output_file
        )

    # ========================================================
    # FINAL DATASET SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "MULTIMODAL FEATURE EXTRACTION COMPLETE"
    )
    print("=" * 70)

    print("\nDataset summary:")

    for split_name in split_names:

        dataframe = all_dataframes[
            split_name
        ]

        print(
            f"{split_name.capitalize():12s}: "
            f"{len(dataframe)} images"
        )

    print("\nFeature architecture:")

    print(
        "ResNet50 features       : 2048"
    )

    print(
        "Handcrafted features    : 13"
    )

    print(
        "Image feature branch    : 2061"
    )

    print(
        "Environmental branch    : 3"
    )

    print(
        "Fusion                  : During model training"
    )

    print("\nOutput files:")

    print(
        "dataset/features/train_features.csv"
    )

    print(
        "dataset/features/validation_features.csv"
    )

    print(
        "dataset/features/test_features.csv"
    )

    print("\nEnvironmental data:")
    print(
        "Matched to every leakage-free image."
    )

    total_processed_images = sum(
        len(df)
        for df in all_dataframes.values()
    )

    unused_environmental_records = (
        len(environmental_data)
        - total_processed_images
    )

    print(
        "Unused original environmental records: "
        f"{unused_environmental_records}"
    )

    print("\nIMPORTANT:")
    print(
        "Environmental values are synthetic and "
        "must be reported as synthetic."
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    main()

