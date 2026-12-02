#preprocessing/preprocess_images.py
from pathlib import Path

import numpy as np
from PIL import Image

from tensorflow.keras.applications.resnet50 import (
    preprocess_input
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset")

IMAGE_SIZE = (224, 224)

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
# LOAD AND PREPROCESS ONE IMAGE
# ============================================================

def load_and_preprocess_image(image_path):
    """
    Load one image and prepare it for ResNet50.

    Steps:
        1. Open image
        2. Convert to RGB
        3. Resize to 224 x 224
        4. Convert to NumPy array
        5. Apply ResNet50 preprocessing
    """

    image = Image.open(image_path)

    # Ensure exactly 3 channels
    image = image.convert("RGB")

    # Resize for ResNet50
    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    # Convert to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # ResNet50 preprocessing
    image_array = preprocess_input(
        image_array
    )

    return image_array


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
# TEST PREPROCESSING
# ============================================================

def test_preprocessing():

    print("=" * 70)
    print("ARECANUT AI - IMAGE PREPROCESSING TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Test one image from each class
    # --------------------------------------------------------

    for class_name in CLASS_NAMES:

        class_folder = (
            DATASET_PATH
            / "train"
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
            f"Original image: "
            f"{image_path}"
        )

        # Original dimensions
        with Image.open(image_path) as image:

            print(
                f"Original size: "
                f"{image.size}"
            )

            print(
                f"Original mode: "
                f"{image.mode}"
            )

        # Preprocess
        processed = load_and_preprocess_image(
            image_path
        )

        print(
            f"Processed shape: "
            f"{processed.shape}"
        )

        print(
            f"Processed dtype: "
            f"{processed.dtype}"
        )

        print(
            f"Processed minimum: "
            f"{processed.min():.4f}"
        )

        print(
            f"Processed maximum: "
            f"{processed.max():.4f}"
        )

    # ========================================================
    # FINAL CHECK
    # ========================================================

    print("\n")
    print("=" * 70)
    print("EXPECTED RESNET50 INPUT")
    print("=" * 70)

    print(
        "Image size : 224 x 224"
    )

    print(
        "Channels   : 3 (RGB)"
    )

    print(
        "Shape      : (224, 224, 3)"
    )

    print("\n")

    print("=" * 70)
    print("PREPROCESSING TEST COMPLETE")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_preprocessing()