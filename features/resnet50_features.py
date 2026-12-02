#features/resnet50_features.py
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset/train")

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
# LOAD RESNET50
# ============================================================

def create_resnet50():

    print("\nLoading ResNet50...")

    model = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    # --------------------------------------------------------
    # Freeze ResNet50
    # --------------------------------------------------------
    #
    # At this stage ResNet50 is being used as a feature
    # extractor. We are not fine-tuning its weights yet.
    #

    model.trainable = False

    print("ResNet50 loaded successfully.")

    print(
        f"Output shape: {model.output_shape}"
    )

    return model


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
# PREPROCESS ONE IMAGE
# ============================================================

def preprocess_image(image_path):

    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image = load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    # --------------------------------------------------------
    # Convert to NumPy
    # --------------------------------------------------------

    image_array = img_to_array(
        image
    )

    # --------------------------------------------------------
    # Add batch dimension
    #
    # (224,224,3)
    #       ↓
    # (1,224,224,3)
    # --------------------------------------------------------

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # --------------------------------------------------------
    # ResNet50 preprocessing
    # --------------------------------------------------------

    image_array = preprocess_input(
        image_array
    )

    return image_array


# ============================================================
# EXTRACT FEATURES FROM ONE IMAGE
# ============================================================

def extract_features(model, image_path):

    processed_image = preprocess_image(
        image_path
    )

    features = model.predict(
        processed_image,
        verbose=0
    )

    # --------------------------------------------------------
    # ResNet50 output:
    #
    # (1,2048)
    #
    # Remove batch dimension:
    #
    # (2048,)
    # --------------------------------------------------------

    features = features.flatten()

    return features


# ============================================================
# TEST RESNET50 FEATURE EXTRACTION
# ============================================================

def test_feature_extraction():

    print("=" * 70)
    print("ARECANUT AI - RESNET50 FEATURE EXTRACTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = create_resnet50()

    # --------------------------------------------------------
    # Process one image from each class
    # --------------------------------------------------------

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
        # Extract features
        # ----------------------------------------------------

        features = extract_features(
            model,
            image_path
        )

        # ----------------------------------------------------
        # Print information
        # ----------------------------------------------------

        print(
            f"Feature vector shape: "
            f"{features.shape}"
        )

        print(
            f"Number of features: "
            f"{len(features)}"
        )

        print(
            f"Data type: "
            f"{features.dtype}"
        )

        print(
            f"Minimum value: "
            f"{features.min():.6f}"
        )

        print(
            f"Maximum value: "
            f"{features.max():.6f}"
        )

        print(
            f"Mean value: "
            f"{features.mean():.6f}"
        )

        # ----------------------------------------------------
        # Display first 10 features
        # ----------------------------------------------------

        print("\nFirst 10 ResNet50 features:")

        for index, value in enumerate(
            features[:10]
        ):

            print(
                f"Feature {index + 1:02d}: "
                f"{value:.6f}"
            )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n")
    print("=" * 70)
    print("RESNET50 FEATURE EXTRACTION TEST COMPLETE")
    print("=" * 70)

    print(
        "\nExpected feature vector shape:"
    )

    print(
        "(2048,)"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_feature_extraction()