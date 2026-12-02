#features/handcrafted_features.py
from pathlib import Path

import cv2
import numpy as np

from skimage.feature import (
    graycomatrix,
    graycoprops
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset/train")

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# FIND IMAGES
# ============================================================

def find_images(folder):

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
# COLOR FEATURES
# ============================================================

def extract_color_features(image):
    """
    Extract six color features.

    Features:
        1. Mean R
        2. Mean G
        3. Mean B
        4. Mean H
        5. Mean S
        6. Mean V
    """

    # --------------------------------------------------------
    # RGB
    # --------------------------------------------------------

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Calculate mean RGB values
    # --------------------------------------------------------

    mean_r = np.mean(
        rgb_image[:, :, 0]
    )

    mean_g = np.mean(
        rgb_image[:, :, 1]
    )

    mean_b = np.mean(
        rgb_image[:, :, 2]
    )

    # --------------------------------------------------------
    # HSV
    # --------------------------------------------------------

    hsv_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    mean_h = np.mean(
        hsv_image[:, :, 0]
    )

    mean_s = np.mean(
        hsv_image[:, :, 1]
    )

    mean_v = np.mean(
        hsv_image[:, :, 2]
    )

    return [
        float(mean_r),
        float(mean_g),
        float(mean_b),
        float(mean_h),
        float(mean_s),
        float(mean_v)
    ]


# ============================================================
# TEXTURE FEATURES
# ============================================================

def calculate_entropy(gray_image):
    """
    Calculate grayscale entropy.
    """

    histogram = cv2.calcHist(
        [gray_image],
        [0],
        None,
        [256],
        [0, 256]
    )

    histogram = histogram.flatten()

    probability = histogram / (
        np.sum(histogram) + 1e-10
    )

    probability = probability[
        probability > 0
    ]

    entropy = -np.sum(
        probability
        * np.log2(probability)
    )

    return float(entropy)


def extract_texture_features(image):
    """
    Extract seven texture features using GLCM.

    Features:
        1. Contrast
        2. Dissimilarity
        3. Homogeneity
        4. Energy
        5. Correlation
        6. ASM
        7. Entropy
    """

    # --------------------------------------------------------
    # Convert to grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------------
    # Reduce gray levels.
    #
    # 256 levels can create a large GLCM.
    # 32 levels gives a compact representation.
    # --------------------------------------------------------

    gray_quantized = (
        gray / 8
    ).astype(
        np.uint8
    )

    # Values now range from 0 to 31.

    # --------------------------------------------------------
    # Create GLCM
    # --------------------------------------------------------

    glcm = graycomatrix(
        gray_quantized,
        distances=[1],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=32,
        symmetric=True,
        normed=True
    )

    # --------------------------------------------------------
    # Calculate GLCM properties
    # --------------------------------------------------------

    contrast = np.mean(
        graycoprops(
            glcm,
            "contrast"
        )
    )

    dissimilarity = np.mean(
        graycoprops(
            glcm,
            "dissimilarity"
        )
    )

    homogeneity = np.mean(
        graycoprops(
            glcm,
            "homogeneity"
        )
    )

    energy = np.mean(
        graycoprops(
            glcm,
            "energy"
        )
    )

    correlation = np.mean(
        graycoprops(
            glcm,
            "correlation"
        )
    )

    asm = np.mean(
        graycoprops(
            glcm,
            "ASM"
        )
    )

    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    entropy = calculate_entropy(
        gray
    )

    return [
        float(contrast),
        float(dissimilarity),
        float(homogeneity),
        float(energy),
        float(correlation),
        float(asm),
        float(entropy)
    ]


# ============================================================
# ALL HANDCRAFTED FEATURES
# ============================================================

def extract_handcrafted_features(image):
    """
    Extract all 13 handcrafted features.

    Returns:
        NumPy array with shape (13,)
    """

    color_features = extract_color_features(
        image
    )

    texture_features = extract_texture_features(
        image
    )

    features = (
        color_features
        + texture_features
    )

    return np.array(
        features,
        dtype=np.float32
    )


# ============================================================
# TEST EXTRACTION
# ============================================================

def test_feature_extraction():

    print("=" * 70)
    print("ARECANUT AI - HANDCRAFTED FEATURE EXTRACTION")
    print("=" * 70)

    for class_name in CLASS_NAMES:

        class_folder = (
            DATASET_PATH
            / class_name
        )

        images = find_images(
            class_folder
        )

        if not images:

            print(
                f"\nNo images found for "
                f"{class_name}"
            )

            continue

        image_path = images[0]

        print("\n" + "-" * 70)
        print(
            f"CLASS: {class_name}"
        )
        print("-" * 70)

        print(
            f"Image: {image_path}"
        )

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            print(
                "ERROR: Could not read image."
            )

            continue

        # ----------------------------------------------------
        # Resize for consistent feature extraction
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            (224, 224)
        )

        # ----------------------------------------------------
        # Extract features
        # ----------------------------------------------------

        features = extract_handcrafted_features(
            image
        )

        # ----------------------------------------------------
        # Print features
        # ----------------------------------------------------

        print(
            f"Feature vector shape: "
            f"{features.shape}"
        )

        print(
            f"Number of features: "
            f"{len(features)}"
        )

        feature_names = [
            "Mean_R",
            "Mean_G",
            "Mean_B",
            "Mean_H",
            "Mean_S",
            "Mean_V",
            "GLCM_Contrast",
            "GLCM_Dissimilarity",
            "GLCM_Homogeneity",
            "GLCM_Energy",
            "GLCM_Correlation",
            "GLCM_ASM",
            "Entropy"
        ]

        print("\nFEATURE VALUES")
        print("-" * 70)

        for name, value in zip(
            feature_names,
            features
        ):

            print(
                f"{name:<25}: "
                f"{value:.6f}"
            )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "HANDCRAFTED FEATURE TEST COMPLETE"
    )
    print("=" * 70)

    print(
        "\nExpected feature vector:"
    )

    print(
        "(13,)"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_feature_extraction()