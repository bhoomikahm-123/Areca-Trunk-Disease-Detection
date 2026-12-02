
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

import joblib


# ============================================================
# SETTINGS
# ============================================================

TEST_FILE = os.path.join(
    "dataset",
    "prepared_leakage_free",
    "test_prepared.npz"
)

IMAGE_SCALER_FILE = os.path.join(
    "models",
    "leakage_free_image_scaler.pkl"
)

ENVIRONMENT_SCALER_FILE = os.path.join(
    "models",
    "leakage_free_environment_scaler.pkl"
)

MODEL_FILE = os.path.join(
    "models",
    "leakage_free_multimodal_model_best.keras"
)

OUTPUT_DIR = os.path.join(
    "results",
    "leakage_free_test"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


EXPECTED_IMAGE_FEATURES = 2061
EXPECTED_ENVIRONMENTAL_FEATURES = 3

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("LEAKAGE-FREE MULTIMODAL TEST DATASET EVALUATION")
print("=" * 70)

print("\nModel:")
print(MODEL_FILE)

print("\nTest dataset:")
print(TEST_FILE)


# ============================================================
# CHECK FILES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING REQUIRED FILES")
print("=" * 70)

required_files = [
    TEST_FILE,
    IMAGE_SCALER_FILE,
    ENVIRONMENT_SCALER_FILE,
    MODEL_FILE
]

for file_path in required_files:

    print(f"\n{file_path}")

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{file_path}"
        )

print("\nAll required files found.")


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING LEAKAGE-FREE TEST DATA")
print("=" * 70)

test_data = np.load(TEST_FILE)

print("\nAvailable arrays:")

for key in test_data.files:
    print(f"  {key}: {test_data[key].shape}")


# ============================================================
# EXTRACT ARRAYS
# ============================================================

required_arrays = [
    "X_image",
    "X_environment",
    "y"
]

for array_name in required_arrays:

    if array_name not in test_data.files:

        raise KeyError(
            f"Required array '{array_name}' "
            f"not found in {TEST_FILE}"
        )


X_image_test = test_data["X_image"].astype(
    np.float32
)

X_environment_test = test_data["X_environment"].astype(
    np.float32
)

y_test = test_data["y"].astype(
    np.int32
)


# ============================================================
# SHAPE VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING TEST DATA SHAPES")
print("=" * 70)

print(
    f"\nImage features        : "
    f"{X_image_test.shape}"
)

print(
    f"Environmental features: "
    f"{X_environment_test.shape}"
)

print(
    f"Labels                : "
    f"{y_test.shape}"
)


if X_image_test.ndim != 2:

    raise ValueError(
        "Image feature array must be 2-dimensional."
    )


if X_environment_test.ndim != 2:

    raise ValueError(
        "Environmental feature array must be 2-dimensional."
    )


if y_test.ndim != 1:

    raise ValueError(
        "Label array must be 1-dimensional."
    )


if X_image_test.shape[1] != EXPECTED_IMAGE_FEATURES:

    raise ValueError(
        f"Expected {EXPECTED_IMAGE_FEATURES} image features "
        f"but found {X_image_test.shape[1]}."
    )


if X_environment_test.shape[1] != EXPECTED_ENVIRONMENTAL_FEATURES:

    raise ValueError(
        f"Expected {EXPECTED_ENVIRONMENTAL_FEATURES} "
        f"environmental features but found "
        f"{X_environment_test.shape[1]}."
    )


if not (
    len(X_image_test)
    == len(X_environment_test)
    == len(y_test)
):

    raise ValueError(
        "Image, environmental, and label sample counts "
        "do not match."
    )


print("\nShape validation: PASSED")


# ============================================================
# MISSING / INFINITE VALUE CHECK
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING TEST FEATURES")
print("=" * 70)

image_missing = np.isnan(X_image_test).sum()
image_infinite = np.isinf(X_image_test).sum()

environment_missing = np.isnan(
    X_environment_test
).sum()

environment_infinite = np.isinf(
    X_environment_test
).sum()


print(
    f"\nImage missing values          : "
    f"{image_missing}"
)

print(
    f"Image infinite values         : "
    f"{image_infinite}"
)

print(
    f"Environmental missing values  : "
    f"{environment_missing}"
)

print(
    f"Environmental infinite values : "
    f"{environment_infinite}"
)


if image_missing > 0 or environment_missing > 0:

    raise ValueError(
        "Missing values detected in test features."
    )


if image_infinite > 0 or environment_infinite > 0:

    raise ValueError(
        "Infinite values detected in test features."
    )


print("\nFeature validation: PASSED")


# ============================================================
# TEST CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("TEST CLASS DISTRIBUTION")
print("=" * 70)

for class_id, class_name in enumerate(CLASS_NAMES):

    count = np.sum(
        y_test == class_id
    )

    print(
        f"{class_name:15s} : {count:4d}"
    )


print(
    f"\nTotal test images : {len(y_test)}"
)


# ============================================================
# LOAD IMAGE SCALER
# ============================================================

print("\n" + "=" * 70)
print("LOADING IMAGE SCALER")
print("=" * 70)

image_scaler = joblib.load(
    IMAGE_SCALER_FILE
)

print("\nImage scaler loaded successfully.")

print(
    "Image scaler was fitted on TRAINING data only."
)


# ============================================================
# LOAD ENVIRONMENTAL SCALER
# ============================================================

print("\n" + "=" * 70)
print("LOADING ENVIRONMENTAL SCALER")
print("=" * 70)

environment_scaler = joblib.load(
    ENVIRONMENT_SCALER_FILE
)

print(
    "\nEnvironmental scaler loaded successfully."
)

print(
    "Environmental scaler was fitted on "
    "TRAINING data only."
)


# ============================================================
# SCALE TEST FEATURES
# ============================================================

print("\n" + "=" * 70)
print("SCALING TEST FEATURES")
print("=" * 70)

X_image_test_scaled = image_scaler.transform(
    X_image_test
).astype(np.float32)

X_environment_test_scaled = environment_scaler.transform(
    X_environment_test
).astype(np.float32)


print(
    f"\nScaled image features         : "
    f"{X_image_test_scaled.shape}"
)

print(
    f"Scaled environmental features : "
    f"{X_environment_test_scaled.shape}"
)

print(
    "\nTest data was transformed only."
)

print(
    "No scaler was fitted using test data."
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MULTIMODAL MODEL")
print("=" * 70)

model = keras.models.load_model(
    MODEL_FILE
)

print("\nModel loaded successfully.")

print(
    f"\nModel inputs:"
)

for model_input in model.inputs:

    print(
        f"  {model_input.name} : "
        f"{model_input.shape}"
    )

print(
    f"\nModel output shape: "
    f"{model.output_shape}"
)


# ============================================================
# MODEL INPUT VALIDATION
# ============================================================

if len(model.inputs) != 2:

    raise ValueError(
        "Expected a two-input multimodal model "
        "(image + environmental)."
    )


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTING LEAKAGE-FREE TEST DATA")
print("=" * 70)

probabilities = model.predict(
    {
        "image_features": X_image_test_scaled,
        "environmental_features": X_environment_test_scaled
    },
    batch_size=32,
    verbose=1
)


predicted_labels = np.argmax(
    probabilities,
    axis=1
)


confidence = np.max(
    probabilities,
    axis=1
)


# ============================================================
# CALCULATE METRICS
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE-FREE MULTIMODAL TEST RESULTS")
print("=" * 70)


accuracy = accuracy_score(
    y_test,
    predicted_labels
)


precision = precision_score(
    y_test,
    predicted_labels,
    average="weighted",
    zero_division=0
)


recall = recall_score(
    y_test,
    predicted_labels,
    average="weighted",
    zero_division=0
)


f1 = f1_score(
    y_test,
    predicted_labels,
    average="weighted",
    zero_division=0
)


balanced_accuracy = balanced_accuracy_score(
    y_test,
    predicted_labels
)


correct = np.sum(
    predicted_labels == y_test
)


incorrect = len(y_test) - correct


print(
    f"\nTest images       : {len(y_test)}"
)

print(
    f"Correct           : {correct}"
)

print(
    f"Incorrect         : {incorrect}"
)

print(
    f"\nAccuracy          : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Weighted Precision: {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Weighted Recall   : {recall:.4f} "
    f"({recall * 100:.2f}%)"
)

print(
    f"Weighted F1       : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print(
    f"Balanced Accuracy : {balanced_accuracy:.4f} "
    f"({balanced_accuracy * 100:.2f}%)"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    predicted_labels,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print("\n")
print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=[0, 1, 2]
)

print("\n")
print(cm)





# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "true_label":
        y_test,

    "true_class":
        [
            CLASS_NAMES[x]
            for x in y_test
        ],

    "predicted_label":
        predicted_labels,

    "predicted_class":
        [
            CLASS_NAMES[x]
            for x in predicted_labels
        ],

    "confidence":
        confidence,

    "correct":
        predicted_labels == y_test
})


prediction_file = os.path.join(
    OUTPUT_DIR,
    "leakage_free_multimodal_test_predictions.csv"
)


prediction_df.to_csv(
    prediction_file,
    index=False
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "leakage_free_multimodal_test_classification_report.txt"
)


with open(
    report_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "ARECANUT AI - LEAKAGE-FREE MULTIMODAL TEST EVALUATION\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        "Model: leakage_free_multimodal_model_best.keras\n"
    )

    f.write(
        "Test dataset: leakage-free test set\n"
    )

    f.write(
        "Environmental data: synthetic\n\n"
    )

    f.write(
        f"Test images : {len(y_test)}\n"
    )

    f.write(
        f"Correct     : {correct}\n"
    )

    f.write(
        f"Incorrect   : {incorrect}\n\n"
    )

    f.write(
        f"Accuracy    : {accuracy:.4f} "
        f"({accuracy * 100:.2f}%)\n"
    )

    f.write(
        f"Precision   : {precision:.4f} "
        f"({precision * 100:.2f}%)\n"
    )

    f.write(
        f"Recall      : {recall:.4f} "
        f"({recall * 100:.2f}%)\n"
    )

    f.write(
        f"F1 Score    : {f1:.4f} "
        f"({f1 * 100:.2f}%)\n"
    )

    f.write(
        f"Balanced Accuracy : {balanced_accuracy:.4f} "
        f"({balanced_accuracy * 100:.2f}%)\n\n"
    )

    f.write(
        "Classification Report\n"
    )

    f.write(
        "=" * 60 + "\n"
    )

    f.write(
        report
    )

    f.write(
        "\n\nConfusion Matrix\n"
    )

    f.write(
        "=" * 60 + "\n"
    )

    f.write(
        str(cm)
    )


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_file = os.path.join(
    OUTPUT_DIR,
    "leakage_free_multimodal_test_confusion_matrix.csv"
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_df.to_csv(
    cm_file
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "leakage_free_multimodal_test_summary.csv"
)

summary_df = pd.DataFrame({

    "metric": [
        "Test Images",
        "Correct",
        "Incorrect",
        "Accuracy",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1",
        "Balanced Accuracy"
    ],

    "value": [
        len(y_test),
        correct,
        incorrect,
        accuracy,
        precision,
        recall,
        f1,
        balanced_accuracy
    ]
})

summary_df.to_csv(
    summary_file,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE-FREE MULTIMODAL TEST EVALUATION COMPLETE")
print("=" * 70)

print(
    f"\nAccuracy          : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Weighted Precision: "
    f"{precision * 100:.2f}%"
)

print(
    f"Weighted Recall   : "
    f"{recall * 100:.2f}%"
)

print(
    f"Weighted F1       : "
    f"{f1 * 100:.2f}%"
)

print(
    f"Balanced Accuracy : "
    f"{balanced_accuracy * 100:.2f}%"
)

print("\nSaved files:")

print(
    f"1. {prediction_file}"
)

print(
    f"2. {report_file}"
)

print(
    f"3. {cm_file}"
)

print(
    f"4. {summary_file}"
)

print("\n" + "=" * 70)
print("IMPORTANT")
print("=" * 70)

print(
    "\nThis evaluation uses the untouched "
    "leakage-free TEST dataset."
)

print(
    "The best model was selected using validation "
    "performance during training."
)

print(
    "The test dataset was NOT used for model selection."
)


print("=" * 70)

