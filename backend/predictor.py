#predictor.py
import os
import sys
import numpy as np
import cv2
import joblib

from pathlib import Path
from tensorflow import keras

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT EXISTING FEATURE EXTRACTION FUNCTIONS
# ============================================================

from features.resnet50_features import (
    create_resnet50,
    extract_features
)

from features.handcrafted_features import (
    extract_handcrafted_features
)


# ============================================================
# PATHS
# ============================================================

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "leakage_free_multimodal_model_best.keras"
)

IMAGE_SCALER_FILE = (
    PROJECT_ROOT
    / "models"
    / "leakage_free_image_scaler.pkl"
)

ENVIRONMENT_SCALER_FILE = (
    PROJECT_ROOT
    / "models"
    / "leakage_free_environment_scaler.pkl"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

IMAGE_FEATURES = 2061
ENVIRONMENT_FEATURES = 3

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]


# ============================================================
# LOAD MODELS AND SCALERS
# ============================================================

print("=" * 70)
print("ARECANUT AI - LOADING PREDICTION SYSTEM")
print("=" * 70)


print("\nLoading ResNet50 feature extractor...")

resnet_model = create_resnet50()

print("ResNet50 feature extractor ready.")


print("\nLoading multimodal classification model...")

if not MODEL_FILE.exists():

    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_FILE}"
    )

multimodal_model = keras.models.load_model(
    MODEL_FILE
)

print(
    "Multimodal classification model loaded."
)


print("\nLoading image scaler...")

if not IMAGE_SCALER_FILE.exists():

    raise FileNotFoundError(
        f"Image scaler not found:\n{IMAGE_SCALER_FILE}"
    )

image_scaler = joblib.load(
    IMAGE_SCALER_FILE
)

print("Image scaler loaded.")


print("\nLoading environmental scaler...")

if not ENVIRONMENT_SCALER_FILE.exists():

    raise FileNotFoundError(
        f"Environmental scaler not found:\n"
        f"{ENVIRONMENT_SCALER_FILE}"
    )

environment_scaler = joblib.load(
    ENVIRONMENT_SCALER_FILE
)

print("Environmental scaler loaded.")


# ============================================================
# VALIDATE MODEL
# ============================================================

print("\nValidating multimodal model...")

if len(multimodal_model.inputs) != 2:

    raise ValueError(
        "Expected multimodal model with two inputs."
    )


print(
    f"Image input: "
    f"{multimodal_model.inputs[0].shape}"
)

print(
    f"Environmental input: "
    f"{multimodal_model.inputs[1].shape}"
)

print(
    f"Output: "
    f"{multimodal_model.output_shape}"
)


# ============================================================
# EXTRACT IMAGE FEATURES
# ============================================================

def extract_image_features(image_path):
    """
    Extract the same 2061 image features used during training.

    2048 ResNet50 features
    +
    13 handcrafted features
    =
    2061 image features
    """

    image_path = Path(image_path)

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )


    # --------------------------------------------------------
    # ResNet50 features
    # --------------------------------------------------------

    resnet_features = extract_features(
        resnet_model,
        image_path
    )


    # --------------------------------------------------------
    # Load image for handcrafted features
    # --------------------------------------------------------

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        raise ValueError(
            f"Could not read image:\n{image_path}"
        )


    # --------------------------------------------------------
    # Resize exactly as training pipeline
    # --------------------------------------------------------

    image = cv2.resize(
        image,
        (224, 224)
    )


    # --------------------------------------------------------
    # Handcrafted features
    # --------------------------------------------------------

    handcrafted_features = (
        extract_handcrafted_features(
            image
        )
    )


    # --------------------------------------------------------
    # Validate feature dimensions
    # --------------------------------------------------------

    if len(resnet_features) != 2048:

        raise ValueError(
            "ResNet50 feature count mismatch. "
            f"Expected 2048, got "
            f"{len(resnet_features)}."
        )


    if len(handcrafted_features) != 13:

        raise ValueError(
            "Handcrafted feature count mismatch. "
            f"Expected 13, got "
            f"{len(handcrafted_features)}."
        )


    # --------------------------------------------------------
    # Concatenate
    # --------------------------------------------------------

    image_features = np.concatenate(
        [
            resnet_features,
            handcrafted_features
        ]
    )


    image_features = image_features.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    if len(image_features) != IMAGE_FEATURES:

        raise ValueError(
            "Final image feature count mismatch. "
            f"Expected {IMAGE_FEATURES}, "
            f"got {len(image_features)}."
        )


    return image_features


# ============================================================
# PREPARE ENVIRONMENTAL FEATURES
# ============================================================

def prepare_environmental_features(
    temperature,
    humidity,
    rainfall
):
    """
    Prepare the three environmental features.

    Order:
        1. temperature
        2. humidity
        3. rainfall
    """

    environmental_features = np.array(
        [
            temperature,
            humidity,
            rainfall
        ],
        dtype=np.float32
    ).reshape(
        1,
        -1
    )


    if environmental_features.shape[1] != 3:

        raise ValueError(
            "Environmental feature count mismatch."
        )


    # --------------------------------------------------------
    # Apply training environmental scaler
    # --------------------------------------------------------

    environmental_scaled = (
        environment_scaler.transform(
            environmental_features
        )
    )


    return environmental_scaled.astype(
        np.float32
    )


# ============================================================
# PREDICT
# ============================================================

def predict(
    image_path,
    temperature,
    humidity,
    rainfall
):
    """
    Predict arecanut disease using:

        Image
            +
        Environmental data

    Returns a dictionary containing:

        predicted class
        class index
        confidence
        probabilities
        environmental values
    """

    print("\n" + "=" * 70)
    print("ARECANUT AI - PREDICTION")
    print("=" * 70)


    # --------------------------------------------------------
    # Validate environmental values
    # --------------------------------------------------------

    temperature = float(
        temperature
    )

    humidity = float(
        humidity
    )

    rainfall = float(
        rainfall
    )


    print(
        f"\nTemperature : {temperature:.2f}"
    )

    print(
        f"Humidity    : {humidity:.2f}"
    )

    print(
        f"Rainfall    : {rainfall:.2f}"
    )


    # --------------------------------------------------------
    # Extract image features
    # --------------------------------------------------------

    print("\nExtracting ResNet50 + handcrafted features...")

    image_features = extract_image_features(
        image_path
    )

    print(
        f"Image feature vector: "
        f"{image_features.shape}"
    )


    # --------------------------------------------------------
    # Scale image features
    # --------------------------------------------------------

    image_features = image_features.reshape(
        1,
        -1
    )

    image_features_scaled = (
        image_scaler.transform(
            image_features
        )
    )

    image_features_scaled = (
        image_features_scaled.astype(
            np.float32
        )
    )


    print(
        f"Scaled image features: "
        f"{image_features_scaled.shape}"
    )


    # --------------------------------------------------------
    # Prepare environmental features
    # --------------------------------------------------------

    environment_features_scaled = (
        prepare_environmental_features(
            temperature,
            humidity,
            rainfall
        )
    )


    print(
        f"Scaled environmental features: "
        f"{environment_features_scaled.shape}"
    )


    # --------------------------------------------------------
    # Multimodal prediction
    # --------------------------------------------------------

    print("\nRunning multimodal prediction...")

    probabilities = multimodal_model.predict(
        {
            "image_features":
                image_features_scaled,

            "environmental_features":
                environment_features_scaled
        },
        verbose=0
    )


    probabilities = probabilities[0]


    # --------------------------------------------------------
    # Predicted class
    # --------------------------------------------------------

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = (
        CLASS_NAMES[predicted_index]
    )

    confidence = float(
        probabilities[predicted_index]
    )


    # --------------------------------------------------------
    # Probability dictionary
    # --------------------------------------------------------

    class_probabilities = {

        CLASS_NAMES[index]:
            float(probabilities[index])

        for index in range(
            len(CLASS_NAMES)
        )
    }


    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("PREDICTION RESULT")
    print("-" * 70)

    print(
        f"\nPredicted class : "
        f"{predicted_class}"
    )

    print(
        f"Confidence      : "
        f"{confidence * 100:.2f}%"
    )


    print("\nClass probabilities:")

    for class_name, probability in (
        class_probabilities.items()
    ):

        print(
            f"  {class_name:15s}: "
            f"{probability * 100:.2f}%"
        )


    print("\n" + "=" * 70)


    # --------------------------------------------------------
    # Return result
    # --------------------------------------------------------

    return {

        "predicted_class":
            predicted_class,

        "predicted_index":
            predicted_index,

        "confidence":
            confidence,

        "probabilities":
            class_probabilities,

        "temperature":
            temperature,

        "humidity":
            humidity,

        "rainfall":
            rainfall
    }


# ============================================================
# TEST FUNCTION
# ============================================================

def test_prediction():
    """
    Test the complete prediction pipeline.

    Uses the first image found in the
    leakage-free test dataset.
    """

    test_directory = (
        PROJECT_ROOT
        / "dataset"
        / "leakage_free"
    )


    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }


    test_images = sorted(
        [
            path
            for path in test_directory.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower()
                in valid_extensions
            )
        ]
    )


    if not test_images:

        raise FileNotFoundError(
            "No test images found in:\n"
            f"{test_directory}"
        )


    image_path = test_images[0]


    print("\n" + "=" * 70)
    print("TESTING COMPLETE PREDICTION PIPELINE")
    print("=" * 70)

    print(
        f"\nTest image:\n{image_path}"
    )


    # --------------------------------------------------------
    # Temporary environmental values for pipeline test
    #
    # These are ONLY to verify that the prediction
    # pipeline works.
    #
    # The website will later replace these values
    # with live weather API values.
    # --------------------------------------------------------

    result = predict(
        image_path=image_path,
        temperature=27.0,
        humidity=75.0,
        rainfall=5.0
    )


    print("\nPrediction pipeline test completed.")

    print(
        f"\nFinal prediction: "
        f"{result['predicted_class']}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_prediction()

