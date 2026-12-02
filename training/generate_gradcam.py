
import os
import sys
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib


# ============================================================
# ADD PROJECT ROOT TO PYTHON PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:

    sys.path.insert(
        0,
        PROJECT_ROOT
    )


# ============================================================
# IMPORT RESNET50
# ============================================================

from tensorflow.keras.applications import ResNet50

from tensorflow.keras.applications.resnet50 import (
    preprocess_input
)


# ============================================================
# IMPORT HANDCRAFTED FEATURES
# ============================================================

from features.handcrafted_features import (
    extract_handcrafted_features
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = os.path.join(
    "dataset",
    "leakage_free",
    "test"
)

MODEL_PATH = os.path.join(
    "models",
    "leakage_free_multimodal_model_best.keras"
)

IMAGE_SCALER_PATH = os.path.join(
    "models",
    "leakage_free_image_scaler.pkl"
)

ENVIRONMENT_SCALER_PATH = os.path.join(
    "models",
    "leakage_free_environment_scaler.pkl"
)

ENVIRONMENTAL_CSV = os.path.join(
    "dataset",
    "environmental",
    "environmental_data.csv"
)

OUTPUT_DIR = os.path.join(
    "results",
    "gradcam"
)

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]

IMAGES_PER_CLASS = 5

RESNET_FEATURES = 2048

HANDCRAFTED_FEATURES = 13

IMAGE_FEATURES = 2061

ENVIRONMENTAL_FEATURES = 3


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("ARECANUT AI - FINAL MULTIMODAL GRAD-CAM")
print("=" * 70)
print()


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

print("=" * 70)
print("CHECKING REQUIRED FILES")
print("=" * 70)

required_files = [
    MODEL_PATH,
    IMAGE_SCALER_PATH,
    ENVIRONMENT_SCALER_PATH,
    ENVIRONMENTAL_CSV
]

for file_path in required_files:

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )

    print(file_path)

print()
print("All required files found.")
print()


# ============================================================
# LOAD FINAL MULTIMODAL MODEL
# ============================================================

print("=" * 70)
print("LOADING FINAL MULTIMODAL MODEL")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")
print()

print("Model inputs:")

for input_tensor in model.inputs:

    print(
        f"  {input_tensor.name}: "
        f"{input_tensor.shape}"
    )

print()

print(
    "Model output shape:",
    model.output.shape
)

print()


# ============================================================
# VALIDATE MODEL INPUTS
# ============================================================

expected_input_names = {
    "image_features",
    "environmental_features"
}

actual_input_names = {
    tensor.name.split(":")[0]
    for tensor in model.inputs
}

if actual_input_names != expected_input_names:

    raise ValueError(
        "Unexpected model input names.\n"
        f"Expected: {expected_input_names}\n"
        f"Found: {actual_input_names}"
    )

print("Model input validation: PASSED")
print()


# ============================================================
# LOAD IMAGE SCALER
# ============================================================

print("=" * 70)
print("LOADING IMAGE SCALER")
print("=" * 70)

image_scaler = joblib.load(
    IMAGE_SCALER_PATH
)

print("Image scaler loaded successfully.")

print(
    "Image scaler feature count:",
    len(image_scaler.mean_)
)

if len(image_scaler.mean_) != IMAGE_FEATURES:

    raise ValueError(
        "Image scaler dimension mismatch."
    )

print(
    "Image scaler dimension validation: PASSED"
)

print()


# ============================================================
# LOAD ENVIRONMENTAL SCALER
# ============================================================

print("=" * 70)
print("LOADING ENVIRONMENTAL SCALER")
print("=" * 70)

environment_scaler = joblib.load(
    ENVIRONMENT_SCALER_PATH
)

print(
    "Environmental scaler loaded successfully."
)

print(
    "Environmental scaler feature count:",
    len(environment_scaler.mean_)
)

if len(environment_scaler.mean_) != ENVIRONMENTAL_FEATURES:

    raise ValueError(
        "Environmental scaler dimension mismatch."
    )

print(
    "Environmental scaler dimension validation: PASSED"
)

print()


# ============================================================
# LOAD ENVIRONMENTAL DATA
# ============================================================

print("=" * 70)
print("LOADING ENVIRONMENTAL DATA")
print("=" * 70)

environmental_df = pd.read_csv(
    ENVIRONMENTAL_CSV
)

required_columns = [
    "image_name",
    "temperature",
    "humidity",
    "rainfall"
]

for column in required_columns:

    if column not in environmental_df.columns:

        raise ValueError(
            f"Missing environmental column: {column}"
        )


environmental_lookup = {}

for _, row in environmental_df.iterrows():

    image_name = str(
        row["image_name"]
    )

    environmental_lookup[image_name] = np.array(
        [
            float(row["temperature"]),
            float(row["humidity"]),
            float(row["rainfall"])
        ],
        dtype=np.float32
    )


print(
    "Environmental records:",
    len(environmental_lookup)
)

print()


# ============================================================
# LOAD RESNET50
# ============================================================

print("=" * 70)
print("LOADING RESNET50")
print("=" * 70)

resnet = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling=None,
    input_shape=(224, 224, 3)
)

resnet.trainable = False

print("ResNet50 loaded successfully.")
print()


# ============================================================
# FIND LAST CONVOLUTIONAL LAYER
# ============================================================

last_conv_layer = None

for layer in reversed(resnet.layers):

    try:

        output_shape = layer.output.shape

        if len(output_shape) == 4:

            last_conv_layer = layer

            break

    except Exception:

        continue


if last_conv_layer is None:

    raise ValueError(
        "Could not find ResNet50 convolutional layer."
    )


print(
    "Grad-CAM layer:",
    last_conv_layer.name
)

print(
    "Grad-CAM layer output:",
    last_conv_layer.output.shape
)

print()


# ============================================================
# CREATE RESNET GRADIENT MODEL
# ============================================================

resnet_grad_model = tf.keras.models.Model(
    inputs=resnet.input,
    outputs=[
        last_conv_layer.output,
        resnet.output
    ]
)


# ============================================================
# VALID IMAGE EXTENSIONS
# ============================================================

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


# ============================================================
# FIND TEST IMAGES
# ============================================================

def get_images(class_name):

    class_dir = os.path.join(
        DATASET_DIR,
        class_name
    )

    if not os.path.exists(class_dir):

        print(
            f"WARNING: Directory not found: {class_dir}"
        )

        return []

    files = []

    for filename in sorted(
        os.listdir(class_dir)
    ):

        if filename.lower().endswith(
            VALID_EXTENSIONS
        ):

            files.append(
                os.path.join(
                    class_dir,
                    filename
                )
            )

    return files


# ============================================================
# PREPARE IMAGE
# ============================================================

def prepare_image(image):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        rgb,
        IMG_SIZE
    )

    array = np.asarray(
        resized,
        dtype=np.float32
    )

    array = np.expand_dims(
        array,
        axis=0
    )

    array = preprocess_input(
        array
    )

    return array


# ============================================================
# EXTRACT HANDCRAFTED FEATURES
# ============================================================

def get_handcrafted_features(image):

    # --------------------------------------------------------
    # The existing handcrafted feature extractor expects
    # a BGR image and performs its own BGR -> RGB conversion
    # for color features.
    # --------------------------------------------------------

    resized = cv2.resize(
        image,
        IMG_SIZE
    )

    features = extract_handcrafted_features(
        resized
    )

    features = np.asarray(
        features,
        dtype=np.float32
    ).reshape(-1)

    if features.shape[0] != HANDCRAFTED_FEATURES:

        raise ValueError(
            "Handcrafted feature dimension mismatch.\n"
            f"Expected: {HANDCRAFTED_FEATURES}\n"
            f"Found: {features.shape[0]}"
        )

    return features


# ============================================================
# GET ENVIRONMENTAL FEATURES
# ============================================================

def get_environmental_features(image_path):

    filename = os.path.basename(
        image_path
    )

    if filename not in environmental_lookup:

        raise ValueError(
            "Environmental data not found for:\n"
            f"{filename}"
        )

    features = environmental_lookup[
        filename
    ]

    return features.reshape(
        1,
        ENVIRONMENTAL_FEATURES
    )


# ============================================================
# SCALE IMAGE FEATURES WHILE PRESERVING GRADIENT
# ============================================================

def scale_image_features_tensor(
    features
):

    scaler_mean = tf.constant(
        image_scaler.mean_,
        dtype=tf.float32
    )

    scaler_scale = tf.constant(
        image_scaler.scale_,
        dtype=tf.float32
    )

    scaled_features = (
        features - scaler_mean
    ) / scaler_scale

    return scaled_features


# ============================================================
# SCALE ENVIRONMENTAL FEATURES
# ============================================================

def scale_environmental_features(
    features
):

    scaled = environment_scaler.transform(
        features
    )

    return np.asarray(
        scaled,
        dtype=np.float32
    )


# ============================================================
# FINAL MULTIMODAL GRAD-CAM
# ============================================================

def make_multimodal_gradcam(
    image_array,
    handcrafted_features,
    environmental_features
):

    # --------------------------------------------------------
    # Handcrafted features are fixed numerical inputs for
    # this image. They do not need gradients for Grad-CAM.
    # --------------------------------------------------------

    handcrafted_tensor = tf.convert_to_tensor(
        handcrafted_features.reshape(
            1,
            HANDCRAFTED_FEATURES
        ),
        dtype=tf.float32
    )

    # --------------------------------------------------------
    # Environmental features
    # --------------------------------------------------------

    environmental_scaled = (
        scale_environmental_features(
            environmental_features
        )
    )

    environmental_tensor = tf.convert_to_tensor(
        environmental_scaled,
        dtype=tf.float32
    )

    # --------------------------------------------------------
    # Start gradient calculation
    # --------------------------------------------------------

    with tf.GradientTape() as tape:

        # ----------------------------------------------------
        # ResNet convolutional feature maps
        # ----------------------------------------------------

        conv_outputs, resnet_outputs = (
            resnet_grad_model(
                image_array,
                training=False
            )
        )

        # ----------------------------------------------------
        # EXACT ResNet50 feature extraction used during
        # feature creation:
        #
        # ResNet50 include_top=False
        # pooling="avg"
        #
        # Therefore:
        #
        # 7 x 7 x 2048
        #      ↓
        # Global Average Pooling
        #      ↓
        # 2048
        # ----------------------------------------------------

        resnet_features = tf.reduce_mean(
            resnet_outputs,
            axis=(1, 2)
        )

        # ----------------------------------------------------
        # Combine ResNet features + handcrafted features
        #
        # 2048 + 13 = 2061
        # ----------------------------------------------------

        image_features = tf.concat(
            [
                resnet_features,
                handcrafted_tensor
            ],
            axis=1
        )

        if image_features.shape[1] != IMAGE_FEATURES:

            raise ValueError(
                "Image feature dimension mismatch.\n"
                f"Expected: {IMAGE_FEATURES}\n"
                f"Found: {image_features.shape[1]}"
            )

        # ----------------------------------------------------
        # Apply training-fitted image scaler.
        #
        # IMPORTANT:
        # This implementation keeps the TensorFlow gradient
        # path intact.
        # ----------------------------------------------------

        image_features_scaled = (
            scale_image_features_tensor(
                image_features
            )
        )

        # ----------------------------------------------------
        # FINAL MULTIMODAL MODEL
        # ----------------------------------------------------

        predictions = model(
            {
                "image_features":
                    image_features_scaled,

                "environmental_features":
                    environmental_tensor
            },
            training=False
        )

        # ----------------------------------------------------
        # Determine predicted class
        # ----------------------------------------------------

        predicted_class = tf.argmax(
            predictions[0]
        )

        # ----------------------------------------------------
        # Score of the predicted class
        #
        # Grad-CAM explains this actual model decision.
        # ----------------------------------------------------

        class_score = predictions[
            0,
            predicted_class
        ]

    # ========================================================
    # CALCULATE GRADIENT
    # ========================================================

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise ValueError(
            "Gradient calculation failed."
        )

    # ========================================================
    # GLOBAL AVERAGE POOLING OF GRADIENTS
    # ========================================================

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    conv_output = conv_outputs[0]

    pooled_gradient = pooled_gradients[0]

    # ========================================================
    # WEIGHT FEATURE MAPS
    # ========================================================

    heatmap = tf.reduce_sum(
        conv_output * pooled_gradient,
        axis=-1
    )

    # ========================================================
    # KEEP POSITIVE CONTRIBUTIONS
    # ========================================================

    heatmap = tf.maximum(
        heatmap,
        0
    )

    # ========================================================
    # NORMALIZE
    # ========================================================

    maximum = tf.reduce_max(
        heatmap
    )

    heatmap = heatmap / (
        maximum + 1e-8
    )

    return (
        heatmap.numpy(),
        int(predicted_class.numpy()),
        predictions.numpy()[0]
    )


# ============================================================
# SAVE GRAD-CAM
# ============================================================

def save_gradcam(
    original_image,
    heatmap,
    output_path
):

    # --------------------------------------------------------
    # Resize heatmap to original image size
    # --------------------------------------------------------

    heatmap = cv2.resize(
        heatmap,
        (
            original_image.shape[1],
            original_image.shape[0]
        )
    )

    # --------------------------------------------------------
    # Convert to 8-bit
    # --------------------------------------------------------

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    # --------------------------------------------------------
    # Create colored heatmap
    # --------------------------------------------------------

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        original_image,
        0.60,
        colored_heatmap,
        0.40,
        0
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    success = cv2.imwrite(
        output_path,
        overlay
    )

    if not success:

        raise IOError(
            f"Could not save Grad-CAM image:\n"
            f"{output_path}"
        )


# ============================================================
# PROCESS TEST IMAGES
# ============================================================

print("=" * 70)
print("GENERATING FINAL MULTIMODAL GRAD-CAM")
print("=" * 70)

print()
print(
    "Grad-CAM target:"
)

print(
    "Actual predicted-class score "
    "from the final multimodal model."
)

print()

total_generated = 0

successful_predictions = 0

failed_predictions = 0


for class_name in CLASS_NAMES:

    print()
    print("-" * 70)

    print(
        f"TRUE CLASS: {class_name}"
    )

    print("-" * 70)

    images = get_images(
        class_name
    )

    print(
        f"Images available: {len(images)}"
    )

    selected_images = images[
        :IMAGES_PER_CLASS
    ]

    for index, image_path in enumerate(
        selected_images,
        start=1
    ):

        try:

            # ------------------------------------------------
            # READ ORIGINAL IMAGE
            # ------------------------------------------------

            original = cv2.imread(
                image_path
            )

            if original is None:

                raise ValueError(
                    "Could not read image."
                )

            # ------------------------------------------------
            # PREPARE RESNET IMAGE
            # ------------------------------------------------

            input_image = prepare_image(
                original
            )

            # ------------------------------------------------
            # HANDCRAFTED FEATURES
            # ------------------------------------------------

            handcrafted_features = (
                get_handcrafted_features(
                    original
                )
            )

            # ------------------------------------------------
            # ENVIRONMENTAL FEATURES
            # ------------------------------------------------

            environmental_features = (
                get_environmental_features(
                    image_path
                )
            )

            # ------------------------------------------------
            # GENERATE GRAD-CAM
            # ------------------------------------------------

            (
                heatmap,
                predicted_class,
                probabilities
            ) = make_multimodal_gradcam(
                input_image,
                handcrafted_features,
                environmental_features
            )

            predicted_class_name = (
                CLASS_NAMES[
                    predicted_class
                ]
            )

            confidence = float(
                probabilities[
                    predicted_class
                ]
            )

            # ------------------------------------------------
            # CHECK WHETHER PREDICTION MATCHES TRUE CLASS
            # ------------------------------------------------

            prediction_status = (
                "CORRECT"
                if predicted_class_name == class_name
                else "INCORRECT"
            )

            if prediction_status == "CORRECT":

                successful_predictions += 1

            else:

                print(
                    "WARNING: Prediction differs "
                    "from true class."
                )

            # ------------------------------------------------
            # OUTPUT FILENAME
            # ------------------------------------------------

            filename = os.path.splitext(
                os.path.basename(
                    image_path
                )
            )[0]

            output_filename = (
                f"{class_name}_"
                f"{index}_"
                f"{filename}_"
                f"pred_{predicted_class_name}_"
                f"gradcam.jpg"
            )

            output_path = os.path.join(
                OUTPUT_DIR,
                output_filename
            )

            # ------------------------------------------------
            # SAVE
            # ------------------------------------------------

            save_gradcam(
                original,
                heatmap,
                output_path
            )

            total_generated += 1

            # ------------------------------------------------
            # PRINT RESULT
            # ------------------------------------------------

            print()

            print(
                f"Generated {index}/"
                f"{len(selected_images)}"
            )

            print(
                f"  Image           : "
                f"{os.path.basename(image_path)}"
            )

            print(
                f"  True class      : "
                f"{class_name}"
            )

            print(
                f"  Predicted class : "
                f"{predicted_class_name}"
            )

            print(
                f"  Confidence      : "
                f"{confidence:.4f}"
            )

            print(
                f"  Status          : "
                f"{prediction_status}"
            )

            print(
                f"  Output          : "
                f"{output_path}"
            )

        except Exception as e:

            failed_predictions += 1

            print()

            print(
                f"ERROR processing:"
            )

            print(
                f"  {image_path}"
            )

            print(
                f"  Reason: {e}"
            )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL MULTIMODAL GRAD-CAM COMPLETE")
print("=" * 70)

print(
    f"Total Grad-CAM images generated : "
    f"{total_generated}"
)

print(
    f"Successful predictions          : "
    f"{successful_predictions}"
)

print(
    f"Failed images                   : "
    f"{failed_predictions}"
)

print()

print(
    "Expected images:"
)

print(
    f"  Healthy        : {IMAGES_PER_CLASS}"
)

print(
    f"  Stem_Bleeding  : {IMAGES_PER_CLASS}"
)

print(
    f"  Stem_Cracking  : {IMAGES_PER_CLASS}"
)

print()

print(
    "Output directory:"
)

print(
    OUTPUT_DIR
)

print()

print("=" * 70)
print("GRAD-CAM VALIDATION")
print("=" * 70)

if (
    total_generated == (
        len(CLASS_NAMES)
        * IMAGES_PER_CLASS
    )
    and failed_predictions == 0
):

    print(
        "Grad-CAM generation: PASSED"
    )

else:

    print(
        "Grad-CAM generation: CHECK REQUIRED"
    )

print()

print(
    "The generated heatmaps explain the "
    "predicted-class score of the final "
    "leakage-free multimodal model."
)

print()

print(
    "No model retraining was performed."
)

print("=" * 70)
