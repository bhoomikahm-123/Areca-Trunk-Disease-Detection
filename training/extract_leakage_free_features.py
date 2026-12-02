import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

from skimage.feature import graycomatrix, graycoprops

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = "dataset/leakage_free"
OUTPUT_DIR = "dataset/features_leakage_free"

IMG_SIZE = (224, 224)

# Environmental values
# These are placeholders/default values.
# They must be replaced by your actual environmental-data
# generation/association method if your project uses image-specific
# environmental records.
DEFAULT_TEMPERATURE = 25.0
DEFAULT_HUMIDITY = 70.0
DEFAULT_RAINFALL = 0.0


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD RESNET50
# ============================================================

print("=" * 70)
print("LOADING RESNET50")
print("=" * 70)

resnet = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

print("ResNet50 loaded.")
print()


# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_MAPPING = {
    "Healthy": 0,
    "Stem_Bleeding": 1,
    "Stem_Cracking": 2
}


# ============================================================
# IMAGE FILE SEARCH
# ============================================================

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def get_image_files(folder):
    files = []

    if not os.path.exists(folder):
        return files

    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            if filename.lower().endswith(VALID_EXTENSIONS):
                files.append(os.path.join(root, filename))

    return sorted(files)


# ============================================================
# HANDCRAFTED FEATURES
# ============================================================

def extract_handcrafted_features(image):
    """
    Extract exactly 13 handcrafted visual features.

    1-3   : Mean RGB
    4-6   : Mean HSV
    7-13  : GLCM + entropy
    """

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    image = cv2.resize(image, IMG_SIZE)

    # --------------------------------------------------------
    # RGB features
    # --------------------------------------------------------

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mean_r = float(np.mean(rgb[:, :, 0]))
    mean_g = float(np.mean(rgb[:, :, 1]))
    mean_b = float(np.mean(rgb[:, :, 2]))

    # --------------------------------------------------------
    # HSV features
    # --------------------------------------------------------

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mean_h = float(np.mean(hsv[:, :, 0]))
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))

    # --------------------------------------------------------
    # Grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce grayscale levels to 8 levels
    # This prevents GLCM level-range errors.
    gray_quantized = (gray // 32).astype(np.uint8)

    # Ensure values are in 0-7
    gray_quantized = np.clip(gray_quantized, 0, 7)

    # --------------------------------------------------------
    # GLCM
    # --------------------------------------------------------

    glcm = graycomatrix(
        gray_quantized,
        distances=[1],
        angles=[0],
        levels=8,
        symmetric=True,
        normed=True
    )

    glcm_contrast = float(graycoprops(glcm, "contrast")[0, 0])
    glcm_dissimilarity = float(
        graycoprops(glcm, "dissimilarity")[0, 0]
    )
    glcm_homogeneity = float(
        graycoprops(glcm, "homogeneity")[0, 0]
    )
    glcm_energy = float(
        graycoprops(glcm, "energy")[0, 0]
    )
    glcm_correlation = float(
        graycoprops(glcm, "correlation")[0, 0]
    )
    glcm_asm = float(
        graycoprops(glcm, "ASM")[0, 0]
    )

    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    histogram = histogram.flatten()

    probability = histogram / (np.sum(histogram) + 1e-10)

    probability = probability[probability > 0]

    entropy = float(
        -np.sum(probability * np.log2(probability))
    )

    # --------------------------------------------------------
    # Exactly 13 features
    # --------------------------------------------------------

    features = [
        mean_r,
        mean_g,
        mean_b,
        mean_h,
        mean_s,
        mean_v,
        glcm_contrast,
        glcm_dissimilarity,
        glcm_homogeneity,
        glcm_energy,
        glcm_correlation,
        glcm_asm,
        entropy
    ]

    return np.array(features, dtype=np.float32)


# ============================================================
# RESNET50 FEATURE EXTRACTION
# ============================================================

def extract_resnet_features(image):
    """
    Extract 2048-dimensional ResNet50 feature vector.
    """

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = cv2.resize(
        image_rgb,
        IMG_SIZE
    )

    image_array = np.expand_dims(
        image_rgb.astype(np.float32),
        axis=0
    )

    image_array = preprocess_input(image_array)

    features = resnet.predict(
        image_array,
        verbose=0
    )

    return features.flatten().astype(np.float32)


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(split_name):

    split_dir = os.path.join(
        BASE_DIR,
        split_name
    )

    print("=" * 70)
    print(f"PROCESSING {split_name.upper()} DATASET")
    print("=" * 70)

    all_images = []

    for class_name in CLASS_MAPPING.keys():

        class_dir = os.path.join(
            split_dir,
            class_name
        )

        images = get_image_files(class_dir)

        print(
            f"{class_name:<20}: {len(images)} images"
        )

        for image_path in images:
            all_images.append(
                (
                    image_path,
                    class_name
                )
            )

    print()
    print(f"Total {split_name} images: {len(all_images)}")
    print()

    rows = []

    for index, (image_path, class_name) in enumerate(
        all_images,
        start=1
    ):

        try:

            image = cv2.imread(image_path)

            if image is None:
                print(
                    f"WARNING: Could not read: {image_path}"
                )
                continue

            # ------------------------------------------------
            # ResNet50 features
            # ------------------------------------------------

            resnet_features = extract_resnet_features(
                image
            )

            # ------------------------------------------------
            # 13 handcrafted features
            # ------------------------------------------------

            handcrafted_features = extract_handcrafted_features(
                image
            )

            # ------------------------------------------------
            # Verify dimensions
            # ------------------------------------------------

            if len(resnet_features) != 2048:
                raise ValueError(
                    f"ResNet50 feature count is "
                    f"{len(resnet_features)}, expected 2048"
                )

            if len(handcrafted_features) != 13:
                raise ValueError(
                    f"Handcrafted feature count is "
                    f"{len(handcrafted_features)}, expected 13"
                )

            # ------------------------------------------------
            # Environmental features
            # ------------------------------------------------
            # IMPORTANT:
            # These are currently default values.
            # If your project has image-specific environmental
            # data, replace these values with the corresponding
            # temperature/humidity/rainfall values.

            temperature = DEFAULT_TEMPERATURE
            humidity = DEFAULT_HUMIDITY
            rainfall = DEFAULT_RAINFALL

            # ------------------------------------------------
            # Combine features
            # ------------------------------------------------

            combined_features = np.concatenate(
                [
                    resnet_features,
                    handcrafted_features,
                    [
                        temperature,
                        humidity,
                        rainfall
                    ]
                ]
            )

            if len(combined_features) != 2064:
                raise ValueError(
                    f"Total feature count is "
                    f"{len(combined_features)}, expected 2064"
                )

            # ------------------------------------------------
            # Create row
            # ------------------------------------------------

            row = {}

            # ResNet50 features
            for i, value in enumerate(
                resnet_features,
                start=1
            ):
                row[f"resnet_{i}"] = float(value)

            # Handcrafted features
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
                row[name] = float(value)

            # Environmental features
            row["temperature"] = temperature
            row["humidity"] = humidity
            row["rainfall"] = rainfall

            # Metadata
            row["image_name"] = os.path.basename(
                image_path
            )

            row["label"] = CLASS_MAPPING[
                class_name
            ]

            row["class_name"] = class_name

            rows.append(row)

            if index % 10 == 0 or index == len(all_images):
                print(
                    f"Processed: {index}/{len(all_images)}"
                )

        except Exception as e:

            print()
            print(
                f"ERROR processing: {image_path}"
            )
            print(
                f"Reason: {e}"
            )
            print()

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    df = pd.DataFrame(rows)

    output_file = os.path.join(
        OUTPUT_DIR,
        f"{split_name}_features.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print()
    print("=" * 70)
    print(f"{split_name.upper()} FEATURE EXTRACTION COMPLETE")
    print("=" * 70)

    print(
        f"Images successfully processed : {len(df)}"
    )

    print(
        f"Dataset shape                 : {df.shape}"
    )

    if len(df) > 0:

        visual_features = [
            col for col in df.columns
            if col.startswith("resnet_")
            or col in [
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
        ]

        print()
        print("Feature composition:")
        print(
            f"ResNet50 features             : 2048"
        )
        print(
            f"Handcrafted features          : 13"
        )
        print(
            f"Environmental features        : 3"
        )
        print(
            f"Total ML features             : "
            f"{len(visual_features) + 3}"
        )

        print()
        print("Class distribution:")
        print(
            df["class_name"].value_counts()
        )

    print()
    print(f"Saved to:")
    print(output_file)

    return df


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 70)
print("ARECANUT AI - LEAKAGE-FREE FEATURE EXTRACTION")
print("=" * 70)
print()

train_df = process_split("train")

print()

validation_df = process_split("validation")

print()

test_df = process_split("test")


# ============================================================
# FINAL VALIDATION
# ============================================================

print()
print("=" * 70)
print("FINAL FEATURE EXTRACTION VALIDATION")
print("=" * 70)

print(
    f"Train      : {train_df.shape}"
)

print(
    f"Validation : {validation_df.shape}"
)

print(
    f"Test       : {test_df.shape}"
)

expected_features = 2064

for name, df in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test", test_df)
]:

    if len(df) > 0:

        feature_columns = [
            c for c in df.columns
            if c not in [
                "image_name",
                "label",
                "class_name"
            ]
        ]

        print(
            f"{name} ML features : "
            f"{len(feature_columns)}"
        )

        if len(feature_columns) != expected_features:

            print(
                f"WARNING: {name} has "
                f"{len(feature_columns)} features."
            )

        else:

            print(
                f"{name}: Feature count PASSED"
            )

print()
print("=" * 70)
print("LEAKAGE-FREE FEATURE EXTRACTION COMPLETE")
print("=" * 70)

print()
print("Output directory:")
print(OUTPUT_DIR)

print()
print("Generated files:")
print(
    "1. train_features.csv"
)
print(
    "2. validation_features.csv"
)
print(
    "3. test_features.csv"
)

print()