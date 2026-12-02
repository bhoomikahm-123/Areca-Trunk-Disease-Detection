
import os
import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# ARECANUT AI
# LEAKAGE-FREE MULTIMODAL FUSION MODEL TRAINING
# ============================================================

print("=" * 70)
print("ARECANUT AI - LEAKAGE-FREE MULTIMODAL FUSION MODEL TRAINING")
print("=" * 70)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Feature dimensions
RESNET_FEATURES = 2048
HANDCRAFTED_FEATURES = 13
IMAGE_FEATURES = RESNET_FEATURES + HANDCRAFTED_FEATURES
ENVIRONMENTAL_FEATURES = 3

NUM_CLASSES = 3

EPOCHS = 50
BATCH_SIZE = 32

LEARNING_RATE = 0.0001


# ============================================================
# PATHS
# ============================================================

TRAIN_FILE = os.path.join(
    "dataset",
    "prepared_leakage_free",
    "train_prepared.npz"
)

VAL_FILE = os.path.join(
    "dataset",
    "prepared_leakage_free",
    "validation_prepared.npz"
)

MODEL_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# OUTPUT FILES
# ============================================================

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "leakage_free_multimodal_model.keras"
)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "leakage_free_multimodal_model_best.keras"
)

HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "leakage_free_multimodal_training_history.npy"
)


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "Healthy",
    1: "Stem_Bleeding",
    2: "Stem_Cracking"
}


# ============================================================
# DATASET EXPECTATIONS
# ============================================================

EXPECTED_TRAIN_SAMPLES = 2123
EXPECTED_VAL_SAMPLES = 205


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING LEAKAGE-FREE MULTIMODAL DATA")
print("=" * 70)

print("\nTraining file:")
print(TRAIN_FILE)

print("\nValidation file:")
print(VAL_FILE)


if not os.path.exists(TRAIN_FILE):
    raise FileNotFoundError(
        f"\nTraining file not found:\n{TRAIN_FILE}"
    )

if not os.path.exists(VAL_FILE):
    raise FileNotFoundError(
        f"\nValidation file not found:\n{VAL_FILE}"
    )


train_data = np.load(TRAIN_FILE)
val_data = np.load(VAL_FILE)


# ============================================================
# CHECK REQUIRED KEYS
# ============================================================

print("\nChecking prepared dataset keys...")


required_keys = {
    "X_image",
    "X_environment",
    "y"
}


train_keys = set(train_data.files)
val_keys = set(val_data.files)


print(f"\nTraining keys   : {sorted(train_keys)}")
print(f"Validation keys : {sorted(val_keys)}")


if not required_keys.issubset(train_keys):
    missing = required_keys - train_keys

    raise ValueError(
        f"\nTraining dataset is missing required keys: {missing}"
    )


if not required_keys.issubset(val_keys):
    missing = required_keys - val_keys

    raise ValueError(
        f"\nValidation dataset is missing required keys: {missing}"
    )


print("\nPrepared dataset keys: PASSED")


# ============================================================
# LOAD IMAGE FEATURES
# ============================================================

X_image_train = train_data["X_image"].astype(np.float32)
X_image_val = val_data["X_image"].astype(np.float32)


# ============================================================
# LOAD ENVIRONMENTAL FEATURES
# ============================================================

X_environment_train = (
    train_data["X_environment"].astype(np.float32)
)

X_environment_val = (
    val_data["X_environment"].astype(np.float32)
)


# ============================================================
# LOAD LABELS
# ============================================================

y_train = train_data["y"].astype(np.int32)
y_val = val_data["y"].astype(np.int32)


# ============================================================
# DISPLAY SHAPES
# ============================================================

print("\nLoaded successfully.")

print("\nImage features:")
print(f"Training   : {X_image_train.shape}")
print(f"Validation : {X_image_val.shape}")

print("\nEnvironmental features:")
print(f"Training   : {X_environment_train.shape}")
print(f"Validation : {X_environment_val.shape}")

print("\nLabels:")
print(f"Training   : {y_train.shape}")
print(f"Validation : {y_val.shape}")


# ============================================================
# VERIFY DATASET SIZE
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING DATASET SIZE")
print("=" * 70)


if len(X_image_train) != EXPECTED_TRAIN_SAMPLES:
    raise ValueError(
        f"Unexpected training sample count.\n"
        f"Expected: {EXPECTED_TRAIN_SAMPLES}\n"
        f"Received: {len(X_image_train)}"
    )


if len(X_image_val) != EXPECTED_VAL_SAMPLES:
    raise ValueError(
        f"Unexpected validation sample count.\n"
        f"Expected: {EXPECTED_VAL_SAMPLES}\n"
        f"Received: {len(X_image_val)}"
    )


print(f"\nTraining samples   : {len(X_image_train)} PASSED")
print(f"Validation samples : {len(X_image_val)} PASSED")


# ============================================================
# VERIFY IMAGE FEATURE DIMENSIONS
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING IMAGE FEATURE DIMENSIONS")
print("=" * 70)


if X_image_train.ndim != 2:
    raise ValueError(
        f"Training image features must be 2-dimensional.\n"
        f"Received shape: {X_image_train.shape}"
    )


if X_image_val.ndim != 2:
    raise ValueError(
        f"Validation image features must be 2-dimensional.\n"
        f"Received shape: {X_image_val.shape}"
    )


if X_image_train.shape[1] != IMAGE_FEATURES:
    raise ValueError(
        f"Training image feature count mismatch.\n"
        f"Expected: {IMAGE_FEATURES}\n"
        f"Received: {X_image_train.shape[1]}"
    )


if X_image_val.shape[1] != IMAGE_FEATURES:
    raise ValueError(
        f"Validation image feature count mismatch.\n"
        f"Expected: {IMAGE_FEATURES}\n"
        f"Received: {X_image_val.shape[1]}"
    )


print(f"\nResNet50 features     : {RESNET_FEATURES}")
print(f"Handcrafted features  : {HANDCRAFTED_FEATURES}")
print(f"Total image features  : {IMAGE_FEATURES}")

print("\nTraining image shape:")
print(f"  {X_image_train.shape}")

print("Validation image shape:")
print(f"  {X_image_val.shape}")

print("\nImage feature dimensions: PASSED")


# ============================================================
# VERIFY ENVIRONMENTAL FEATURE DIMENSIONS
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING ENVIRONMENTAL FEATURE DIMENSIONS")
print("=" * 70)


if X_environment_train.ndim != 2:
    raise ValueError(
        "Training environmental features must be 2-dimensional."
    )


if X_environment_val.ndim != 2:
    raise ValueError(
        "Validation environmental features must be 2-dimensional."
    )


if X_environment_train.shape[1] != ENVIRONMENTAL_FEATURES:
    raise ValueError(
        f"Training environmental feature count mismatch.\n"
        f"Expected: {ENVIRONMENTAL_FEATURES}\n"
        f"Received: {X_environment_train.shape[1]}"
    )


if X_environment_val.shape[1] != ENVIRONMENTAL_FEATURES:
    raise ValueError(
        f"Validation environmental feature count mismatch.\n"
        f"Expected: {ENVIRONMENTAL_FEATURES}\n"
        f"Received: {X_environment_val.shape[1]}"
    )


print("\nEnvironmental features:")
print("  - Temperature")
print("  - Humidity")
print("  - Rainfall")

print("\nTraining environmental shape:")
print(f"  {X_environment_train.shape}")

print("Validation environmental shape:")
print(f"  {X_environment_val.shape}")

print("\nEnvironmental feature dimensions: PASSED")


# ============================================================
# VERIFY SAMPLE COUNTS
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING SAMPLE / LABEL COUNTS")
print("=" * 70)


if len(X_image_train) != len(X_environment_train):
    raise ValueError(
        "Training image and environmental sample counts differ."
    )


if len(X_image_val) != len(X_environment_val):
    raise ValueError(
        "Validation image and environmental sample counts differ."
    )


if len(X_image_train) != len(y_train):
    raise ValueError(
        "Training features and labels have different sample counts."
    )


if len(X_image_val) != len(y_val):
    raise ValueError(
        "Validation features and labels have different sample counts."
    )


print("\nTraining image/environment/label alignment: PASSED")
print("Validation image/environment/label alignment: PASSED")


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING MISSING VALUES")
print("=" * 70)


train_image_nan = np.isnan(X_image_train).sum()
val_image_nan = np.isnan(X_image_val).sum()

train_environment_nan = np.isnan(
    X_environment_train
).sum()

val_environment_nan = np.isnan(
    X_environment_val
).sum()


print(
    f"\nTraining image NaN values       : "
    f"{train_image_nan}"
)

print(
    f"Validation image NaN values     : "
    f"{val_image_nan}"
)

print(
    f"Training environmental NaN      : "
    f"{train_environment_nan}"
)

print(
    f"Validation environmental NaN    : "
    f"{val_environment_nan}"
)


if (
    train_image_nan > 0
    or val_image_nan > 0
    or train_environment_nan > 0
    or val_environment_nan > 0
):
    raise ValueError(
        "NaN values detected in prepared multimodal features."
    )


print("\nMissing-value check: PASSED")


# ============================================================
# CHECK INFINITE VALUES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING INFINITE VALUES")
print("=" * 70)


train_image_inf = np.isinf(X_image_train).sum()
val_image_inf = np.isinf(X_image_val).sum()

train_environment_inf = np.isinf(
    X_environment_train
).sum()

val_environment_inf = np.isinf(
    X_environment_val
).sum()


print(
    f"\nTraining image Inf values       : "
    f"{train_image_inf}"
)

print(
    f"Validation image Inf values     : "
    f"{val_image_inf}"
)

print(
    f"Training environmental Inf      : "
    f"{train_environment_inf}"
)

print(
    f"Validation environmental Inf    : "
    f"{val_environment_inf}"
)


if (
    train_image_inf > 0
    or val_image_inf > 0
    or train_environment_inf > 0
    or val_environment_inf > 0
):
    raise ValueError(
        "Infinite values detected in prepared multimodal features."
    )


print("\nFinite-value check: PASSED")


# ============================================================
# VERIFY LABELS
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING LABELS")
print("=" * 70)


valid_labels = set(range(NUM_CLASSES))

train_labels = set(np.unique(y_train))
val_labels = set(np.unique(y_val))


print(f"\nTraining labels   : {sorted(train_labels)}")
print(f"Validation labels : {sorted(val_labels)}")


if not train_labels.issubset(valid_labels):
    raise ValueError(
        f"Invalid training labels found: {train_labels}"
    )


if not val_labels.issubset(valid_labels):
    raise ValueError(
        f"Invalid validation labels found: {val_labels}"
    )


print("\nClass mapping:")

for class_id in range(NUM_CLASSES):
    print(
        f"  {class_id} -> {CLASS_NAMES[class_id]}"
    )


print("\nLabel validation: PASSED")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)


for class_id in range(NUM_CLASSES):

    train_count = int(
        np.sum(y_train == class_id)
    )

    val_count = int(
        np.sum(y_val == class_id)
    )

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:15s} "
        f"Train: {train_count:4d}    "
        f"Validation: {val_count:3d}"
    )


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)


classes = np.unique(y_train)


weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)


class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}


print("\nClass weights:")

for class_id in sorted(class_weights):

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:15s} : "
        f"{class_weights[class_id]:.4f}"
    )


# ============================================================
# FEATURE ARCHITECTURE
# ============================================================

print("\n" + "=" * 70)
print("MULTIMODAL FEATURE ARCHITECTURE")
print("=" * 70)


print(
    f"\nResNet50 branch      : "
    f"{RESNET_FEATURES}"
)

print(
    f"Handcrafted branch   : "
    f"{HANDCRAFTED_FEATURES}"
)

print(
    f"Combined image branch: "
    f"{IMAGE_FEATURES}"
)

print(
    f"Environmental branch : "
    f"{ENVIRONMENTAL_FEATURES}"
)

print("\nFusion architecture:")

print(
    "  Image features (2061)"
    " +"
    " Environmental features (3)"
)

print(
    "  -> Separate branch processing"
)

print(
    "  -> Feature fusion"
)

print(
    "  -> Dense classification layers"
)

print(
    "  -> 3-class softmax output"
)


# ============================================================
# BUILD IMAGE BRANCH
# ============================================================

print("\n" + "=" * 70)
print("BUILDING IMAGE BRANCH")
print("=" * 70)


image_input = keras.Input(
    shape=(IMAGE_FEATURES,),
    name="image_features"
)


image_branch = layers.Dense(
    512,
    activation="relu",
    name="image_dense_512"
)(image_input)


image_branch = layers.BatchNormalization(
    name="image_batch_norm"
)(image_branch)


image_branch = layers.Dropout(
    0.30,
    name="image_dropout"
)(image_branch)


image_branch = layers.Dense(
    256,
    activation="relu",
    name="image_dense_256"
)(image_branch)


image_branch = layers.BatchNormalization(
    name="image_batch_norm_2"
)(image_branch)


image_branch = layers.Dropout(
    0.20,
    name="image_dropout_2"
)(image_branch)


# ============================================================
# BUILD ENVIRONMENTAL BRANCH
# ============================================================

print("\n" + "=" * 70)
print("BUILDING ENVIRONMENTAL BRANCH")
print("=" * 70)


environment_input = keras.Input(
    shape=(ENVIRONMENTAL_FEATURES,),
    name="environmental_features"
)


environment_branch = layers.Dense(
    32,
    activation="relu",
    name="environment_dense_32"
)(environment_input)


environment_branch = layers.BatchNormalization(
    name="environment_batch_norm"
)(environment_branch)


environment_branch = layers.Dropout(
    0.20,
    name="environment_dropout"
)(environment_branch)


environment_branch = layers.Dense(
    16,
    activation="relu",
    name="environment_dense_16"
)(environment_branch)


# ============================================================
# FUSION
# ============================================================

print("\n" + "=" * 70)
print("BUILDING MULTIMODAL FUSION")
print("=" * 70)


fused = layers.Concatenate(
    name="multimodal_fusion"
)([
    image_branch,
    environment_branch
])


print("\nImage branch output:")
print("  256 features")

print("\nEnvironmental branch output:")
print("  16 features")

print("\nFused representation:")
print("  272 features")


# ============================================================
# FUSION CLASSIFIER
# ============================================================

fusion_branch = layers.Dense(
    128,
    activation="relu",
    name="fusion_dense_128"
)(fused)


fusion_branch = layers.BatchNormalization(
    name="fusion_batch_norm"
)(fusion_branch)


fusion_branch = layers.Dropout(
    0.30,
    name="fusion_dropout"
)(fusion_branch)


fusion_branch = layers.Dense(
    64,
    activation="relu",
    name="fusion_dense_64"
)(fusion_branch)


fusion_branch = layers.Dropout(
    0.20,
    name="fusion_dropout_2"
)(fusion_branch)


output = layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="output"
)(fusion_branch)


# ============================================================
# CREATE FINAL MODEL
# ============================================================

model = keras.Model(
    inputs=[
        image_input,
        environment_input
    ],
    outputs=output,
    name="arecanut_leakage_free_multimodal_model"
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

print()

model.summary()


# ============================================================
# COMPILE MODEL
# ============================================================

print("\n" + "=" * 70)
print("COMPILING MULTIMODAL MODEL")
print("=" * 70)


model.compile(

    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


print("\nOptimizer:")
print("  Adam")

print("\nLearning rate:")
print(f"  {LEARNING_RATE}")

print("\nLoss:")
print("  Sparse categorical crossentropy")

print("\nModel compiled successfully.")


# ============================================================
# CALLBACKS
# ============================================================

print("\n" + "=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)


callbacks = [

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    keras.callbacks.ModelCheckpoint(

        filepath=BEST_MODEL_PATH,

        monitor="val_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1
    ),

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=8,

        restore_best_weights=True,

        verbose=1
    ),

    # --------------------------------------------------------
    # Reduce learning rate
    # --------------------------------------------------------

    keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=4,

        min_lr=1e-7,

        verbose=1
    )
]


print("\nCallbacks configured:")
print("  - ModelCheckpoint")
print("  - EarlyStopping")
print("  - ReduceLROnPlateau")


# ============================================================
# TRAINING INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CONFIGURATION")
print("=" * 70)


print(
    f"\nTraining samples       : "
    f"{len(X_image_train)}"
)

print(
    f"Validation samples     : "
    f"{len(X_image_val)}"
)

print(
    f"Image input dimension  : "
    f"{IMAGE_FEATURES}"
)

print(
    f"Environmental input    : "
    f"{ENVIRONMENTAL_FEATURES}"
)

print(
    f"Number of classes      : "
    f"{NUM_CLASSES}"
)

print(
    f"Epochs                 : "
    f"{EPOCHS}"
)

print(
    f"Batch size             : "
    f"{BATCH_SIZE}"
)

print(
    f"Learning rate          : "
    f"{LEARNING_RATE}"
)


# ============================================================
# IMPORTANT LEAKAGE INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE-FREE TRAINING PROTOCOL")
print("=" * 70)


print(
    "\nTraining data:"
)

print(
    "  Only leakage-free TRAIN split is used."
)


print(
    "\nValidation data:"
)

print(
    "  Only leakage-free VALIDATION split is used."
)


print(
    "\nTest data:"
)

print(
    "  NOT loaded."
)

print(
    "  NOT used for training."
)

print(
    "  NOT used for hyperparameter selection."
)


# ============================================================
# START TRAINING
# ============================================================

print("\n" + "=" * 70)
print("STARTING MULTIMODAL MODEL TRAINING")
print("=" * 70)


history = model.fit(

    x={
        "image_features": X_image_train,
        "environmental_features": X_environment_train
    },

    y=y_train,

    validation_data=(

        {
            "image_features": X_image_val,
            "environmental_features": X_environment_val
        },

        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("SAVING FINAL MULTIMODAL MODEL")
print("=" * 70)


model.save(
    FINAL_MODEL_PATH
)


print("\nFinal model saved:")
print(
    f"  {FINAL_MODEL_PATH}"
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

np.save(
    HISTORY_PATH,
    history.history,
    allow_pickle=True
)


print("\nTraining history saved:")
print(
    f"  {HISTORY_PATH}"
)


# ============================================================
# TRAINING STATISTICS
# ============================================================

train_accuracy_history = (
    history.history["accuracy"]
)

val_accuracy_history = (
    history.history["val_accuracy"]
)

train_loss_history = (
    history.history["loss"]
)

val_loss_history = (
    history.history["val_loss"]
)


best_epoch = (
    int(np.argmax(val_accuracy_history)) + 1
)


best_val_accuracy = (
    float(np.max(val_accuracy_history))
)


best_train_accuracy = (
    float(train_accuracy_history[best_epoch - 1])
)


final_train_accuracy = (
    float(train_accuracy_history[-1])
)


final_val_accuracy = (
    float(val_accuracy_history[-1])
)


final_train_loss = (
    float(train_loss_history[-1])
)


final_val_loss = (
    float(val_loss_history[-1])
)


# ============================================================
# OVERFITTING GAP
# ============================================================

accuracy_gap = (
    best_train_accuracy
    - best_val_accuracy
)


# ============================================================
# TRAINING SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE-FREE MULTIMODAL TRAINING COMPLETE")
print("=" * 70)


print(
    f"\nTotal epochs completed : "
    f"{len(history.history['loss'])}"
)


print(
    f"Best epoch             : "
    f"{best_epoch}"
)


print(
    f"\nBest training accuracy : "
    f"{best_train_accuracy:.4f} "
    f"({best_train_accuracy * 100:.2f}%)"
)


print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.4f} "
    f"({best_val_accuracy * 100:.2f}%)"
)


print(
    f"\nFinal training accuracy : "
    f"{final_train_accuracy:.4f} "
    f"({final_train_accuracy * 100:.2f}%)"
)


print(
    f"Final validation accuracy: "
    f"{final_val_accuracy:.4f} "
    f"({final_val_accuracy * 100:.2f}%)"
)


print(
    f"\nFinal training loss      : "
    f"{final_train_loss:.4f}"
)


print(
    f"Final validation loss    : "
    f"{final_val_loss:.4f}"
)


print(
    f"\nBest train-validation accuracy gap: "
    f"{accuracy_gap:.4f} "
    f"({accuracy_gap * 100:.2f} percentage points)"
)


# ============================================================
# OVERFITTING INDICATION
# ============================================================

print("\n" + "=" * 70)
print("OVERFITTING INDICATION")
print("=" * 70)


if accuracy_gap <= 0.05:

    print(
        "\nTraining/validation accuracy gap is <= "
        "5 percentage points."
    )

    print(
        "No large accuracy gap is observed."
    )


elif accuracy_gap <= 0.10:

    print(
        "\nTraining/validation accuracy gap is between "
        "5 and 10 percentage points."
    )

    print(
        "Some overfitting may be present."
    )


else:

    print(
        "\nTraining/validation accuracy gap is > "
        "10 percentage points."
    )

    print(
        "A substantial training-validation gap is present."
    )


# ============================================================
# OUTPUT FILES
# ============================================================

print("\n" + "=" * 70)
print("GENERATED FILES")
print("=" * 70)


print("\nFinal multimodal model:")
print(
    f"  {FINAL_MODEL_PATH}"
)


print("\nBest multimodal model:")
print(
    f"  {BEST_MODEL_PATH}"
)


print("\nTraining history:")
print(
    f"  {HISTORY_PATH}"
)


# ============================================================
# ENVIRONMENTAL DATA WARNING
# ============================================================

print("\n" + "=" * 70)
print("ENVIRONMENTAL DATA NOTE")
print("=" * 70)


print(
    "\nThe environmental features used by this model "
    "are synthetic."
)


print(
    "They must be reported as synthetic environmental data "
    "in the project documentation."
)


# ============================================================
# NEXT STEP
# ============================================================

print("\n" + "=" * 70)
print("NEXT STEP")
print("=" * 70)


print(
    "\nEvaluate the BEST multimodal model "
    "on the leakage-free TEST dataset."
)


print(
    "\nThe test dataset was intentionally not used "
    "during training."
)


print(
    "\nLeakage-free multimodal pipeline:"
)


print(
    "Dataset verification"
    " -> "
    "Leakage removal"
    " -> "
    "Feature extraction"
    " -> "
    "Feature scaling"
    " -> "
    "Multimodal training"
    " -> "
    "TEST evaluation"
)


print("\n" + "=" * 70)

