
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

TRAIN_FEATURES = "dataset/features/train_features.csv"
EXTERNAL_FEATURES = "dataset/features/external_features.csv"

RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("EXTERNAL VISUAL GENERALIZATION EVALUATION")
print("=" * 70)

print("\nLoading training feature dataset...")
train_df = pd.read_csv(TRAIN_FEATURES)

print("Loading external feature dataset...")
external_df = pd.read_csv(EXTERNAL_FEATURES)

print(f"\nTraining dataset shape  : {train_df.shape}")
print(f"External dataset shape : {external_df.shape}")


# ============================================================
# TRAINING VISUAL FEATURE NAMES
# ============================================================

# 2048 ResNet50 features
train_resnet_features = [
    f"resnet_{i}"
    for i in range(1, 2049)
]

# 13 handcrafted features
train_handcrafted_features = [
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

# Total training visual features
train_visual_features = (
    train_resnet_features +
    train_handcrafted_features
)


# ============================================================
# EXTERNAL VISUAL FEATURE NAMES
# ============================================================

# The external feature extraction script stores the
# 2061 visual features as feature_0 ... feature_2060.

external_visual_features = [
    f"feature_{i}"
    for i in range(2061)
]


# ============================================================
# VERIFY SCHEMAS
# ============================================================

print("\nChecking feature schemas...")

missing_train = [
    col
    for col in train_visual_features
    if col not in train_df.columns
]

missing_external = [
    col
    for col in external_visual_features
    if col not in external_df.columns
]

if missing_train:
    print("\nERROR: Missing visual features in training dataset.")
    print(missing_train)
    raise SystemExit(1)

if missing_external:
    print("\nERROR: Missing visual features in external dataset.")
    print(missing_external)
    raise SystemExit(1)


print("Training visual feature schema: OK")
print("External visual feature schema: OK")


# ============================================================
# FEATURE COUNT CHECK
# ============================================================

if len(train_visual_features) != 2061:
    print(
        f"\nERROR: Training visual feature count is "
        f"{len(train_visual_features)}, expected 2061."
    )
    raise SystemExit(1)

if len(external_visual_features) != 2061:
    print(
        f"\nERROR: External visual feature count is "
        f"{len(external_visual_features)}, expected 2061."
    )
    raise SystemExit(1)


print("\nFeature composition:")
print("ResNet50 features       : 2048")
print("Handcrafted features    : 13")
print("Total visual features   : 2061")


# ============================================================
# EXTRACT FEATURES
# ============================================================

X_train = train_df[
    train_visual_features
].values.astype(np.float32)

y_train = train_df[
    "label"
].values.astype(np.int32)


X_external = external_df[
    external_visual_features
].values.astype(np.float32)

y_external = external_df[
    "label"
].values.astype(np.int32)


print("\nExtracted feature shapes:")
print(f"Training visual features : {X_train.shape}")
print(f"External visual features : {X_external.shape}")


# ============================================================
# CHECK LABELS
# ============================================================

valid_labels = {0, 1, 2}

if not set(np.unique(y_train)).issubset(valid_labels):
    print("\nERROR: Invalid labels in training dataset.")
    print(np.unique(y_train))
    raise SystemExit(1)

if not set(np.unique(y_external)).issubset(valid_labels):
    print("\nERROR: Invalid labels in external dataset.")
    print(np.unique(y_external))
    raise SystemExit(1)


# ============================================================
# CHECK INVALID FEATURE VALUES
# ============================================================

if np.isnan(X_train).any():
    print("\nERROR: NaN values found in training features.")
    raise SystemExit(1)

if np.isnan(X_external).any():
    print("\nERROR: NaN values found in external features.")
    raise SystemExit(1)

if np.isinf(X_train).any():
    print("\nERROR: Infinite values found in training features.")
    raise SystemExit(1)

if np.isinf(X_external).any():
    print("\nERROR: Infinite values found in external features.")
    raise SystemExit(1)

print("\nFeature value validation: PASSED")


# ============================================================
# SCALE FEATURES
# ============================================================
#
# IMPORTANT:
# A NEW scaler is fitted ONLY on training visual features.
#
# The existing 2064-feature fusion scaler cannot be reused
# because this experiment intentionally removes the 3
# environmental features.
# ============================================================

print("\nFitting StandardScaler on training visual features...")

visual_scaler = StandardScaler()

X_train_scaled = visual_scaler.fit_transform(
    X_train
)

X_external_scaled = visual_scaler.transform(
    X_external
)

print("Scaling completed.")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nTraining class distribution:")
print(
    train_df["class_name"].value_counts()
)

print("\nExternal class distribution:")
print(
    external_df["class_name"].value_counts()
)


# ============================================================
# BUILD VISUAL-ONLY CLASSIFIER
# ============================================================

print("\n" + "=" * 70)
print("BUILDING VISUAL-ONLY CLASSIFIER")
print("=" * 70)

model = keras.Sequential([
    layers.Input(shape=(2061,)),

    layers.Dense(
        512,
        activation="relu"
    ),

    layers.BatchNormalization(),

    layers.Dropout(0.40),

    layers.Dense(
        256,
        activation="relu"
    ),

    layers.BatchNormalization(),

    layers.Dropout(0.30),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.20),

    layers.Dense(
        3,
        activation="softmax"
    )
])


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(
        classes,
        class_weights_array
    )
}

print("\nClass weights:")
print(class_weights)


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# TRAINING
# ============================================================

print("\nTraining visual-only classifier...")

callbacks = [

    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        restore_best_weights=True
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy",
        factor=0.5,
        patience=4,
        min_lr=1e-7
    )
]


history = model.fit(
    X_train_scaled,
    y_train,

    validation_split=0.10,

    epochs=50,

    batch_size=32,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# EXTERNAL PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING ON EXTERNAL DATASET")
print("=" * 70)

probabilities = model.predict(
    X_external_scaled,
    verbose=1
)

y_pred = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_external,
    y_pred
)

precision = precision_score(
    y_external,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_external,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_external,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\nExternal visual-only results:")
print("-" * 50)

print(
    f"Accuracy  : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision : {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Recall    : {recall:.4f} "
    f"({recall * 100:.2f}%)"
)

print(
    f"F1 Score  : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

class_names = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]

report = classification_report(
    y_external,
    y_pred,

    labels=[0, 1, 2],

    target_names=class_names,

    zero_division=0
)

print("\nClassification Report:")
print(report)


# ============================================================
# SAVE REPORT
# ============================================================

report_path = os.path.join(
    RESULTS_DIR,
    "external_visual_classification_report.txt"
)

with open(
    report_path,
    "w"
) as f:

    f.write(
        "EXTERNAL VISUAL GENERALIZATION EVALUATION\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        "This is a visual-only external evaluation.\n"
    )

    f.write(
        "Visual features: 2048 ResNet50 + "
        "13 handcrafted = 2061.\n"
    )

    f.write(
        "Environmental features were excluded because "
        "the external dataset does not contain real "
        "environmental metadata.\n\n"
    )

    f.write(
        f"External samples: {len(y_external)}\n\n"
    )

    f.write(
        f"Accuracy: {accuracy:.6f}\n"
    )

    f.write(
        f"Precision: {precision:.6f}\n"
    )

    f.write(
        f"Recall: {recall:.6f}\n"
    )

    f.write(
        f"F1 Score: {f1:.6f}\n\n"
    )

    f.write(
        "Classification Report:\n"
    )

    f.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_external,
    y_pred,

    labels=[0, 1, 2]
)

print("Confusion Matrix:")
print(cm)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(7, 6)
)

plt.imshow(cm)

plt.title(
    "External Visual-Only Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

plt.xticks(
    [0, 1, 2],
    class_names,
    rotation=30
)

plt.yticks(
    [0, 1, 2],
    class_names
)

for i in range(3):
    for j in range(3):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

cm_path = os.path.join(
    RESULTS_DIR,
    "external_visual_confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=300
)

plt.close()


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_df = external_df[
    [
        "image_name",
        "label",
        "class_name"
    ]
].copy()

predictions_df[
    "predicted_label"
] = y_pred


label_to_class = {
    0: "Healthy",
    1: "Stem_Bleeding",
    2: "Stem_Cracking"
}


predictions_df[
    "predicted_class"
] = predictions_df[
    "predicted_label"
].map(label_to_class)


predictions_df[
    "correct"
] = (
    predictions_df["label"]
    ==
    predictions_df["predicted_label"]
)


for class_index, class_name in label_to_class.items():

    predictions_df[
        f"prob_{class_name}"
    ] = probabilities[:, class_index]


predictions_path = os.path.join(
    RESULTS_DIR,
    "external_visual_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# SAVE MODEL
# ============================================================

model_path = os.path.join(
    MODELS_DIR,
    "external_visual_model.keras"
)

model.save(
    model_path
)


# ============================================================
# SAVE SCALER
# ============================================================

scaler_path = os.path.join(
    MODELS_DIR,
    "external_visual_scaler.pkl"
)

joblib.dump(
    visual_scaler,
    scaler_path
)


# ============================================================
# FINAL SUMMARY
# ============================================================

correct = int(
    np.sum(
        y_external == y_pred
    )
)

incorrect = int(
    np.sum(
        y_external != y_pred
    )
)


print("\n" + "=" * 70)
print("EXTERNAL EVALUATION COMPLETE")
print("=" * 70)

print(
    f"\nExternal images evaluated : "
    f"{len(y_external)}"
)

print(
    f"Correct predictions       : "
    f"{correct}"
)

print(
    f"Incorrect predictions     : "
    f"{incorrect}"
)

print(
    f"\nAccuracy  : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Precision : "
    f"{precision * 100:.2f}%"
)

print(
    f"Recall    : "
    f"{recall * 100:.2f}%"
)

print(
    f"F1 Score  : "
    f"{f1 * 100:.2f}%"
)

print("\nSaved files:")

print(
    f"1. {predictions_path}"
)

print(
    f"2. {report_path}"
)

print(
    f"3. {cm_path}"
)

print(
    f"4. {model_path}"
)

print(
    f"5. {scaler_path}"
)

print("\nIMPORTANT:")
print(
    "This result is an external visual generalization "
    "experiment using a separately trained visual-only "
    "classifier."
)

print(
    "It is NOT the accuracy of the original 2064-feature "
    "fusion model."
)

print(
    "Original internal fusion-model test accuracy: 98.97%"
)

print("=" * 70)
