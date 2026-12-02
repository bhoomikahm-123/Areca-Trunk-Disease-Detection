
import os
import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

INPUT_SIZE = 2064
NUM_CLASSES = 3

EPOCHS = 50
BATCH_SIZE = 32

# ============================================================
# PATHS
# ============================================================

TRAIN_FILE = os.path.join(
    "dataset", "prepared", "train_prepared.npz"
)

VAL_FILE = os.path.join(
    "dataset", "prepared", "validation_prepared.npz"
)

MODEL_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING PREPARED FEATURE DATA")
print("=" * 70)

train_data = np.load(TRAIN_FILE)
val_data = np.load(VAL_FILE)

X_train = train_data["X"].astype(np.float32)
y_train = train_data["y"].astype(np.int32)

X_val = val_data["X"].astype(np.float32)
y_val = val_data["y"].astype(np.int32)

print(f"X_train : {X_train.shape}")
print(f"y_train : {y_train.shape}")

print(f"X_val   : {X_val.shape}")
print(f"y_val   : {y_val.shape}")


# ============================================================
# VERIFY INPUT SIZE
# ============================================================

if X_train.shape[1] != INPUT_SIZE:
    raise ValueError(
        f"Expected {INPUT_SIZE} features, "
        f"but received {X_train.shape[1]}"
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

class_names = {
    0: "Healthy",
    1: "Stem_Bleeding",
    2: "Stem_Cracking"
}

for class_id in range(NUM_CLASSES):
    train_count = np.sum(y_train == class_id)
    val_count = np.sum(y_val == class_id)

    print(
        f"{class_id} - {class_names[class_id]:15s} "
        f"Train: {train_count:4d}  "
        f"Validation: {val_count:3d}"
    )


# ============================================================
# CLASS WEIGHTS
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

for class_id, weight in class_weights.items():
    print(
        f"{class_names[class_id]:15s}: "
        f"{weight:.4f}"
    )


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING CLASSIFIER")
print("=" * 70)

model = keras.Sequential([
    layers.Input(shape=(INPUT_SIZE,)),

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
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "arecanut_fusion_model.keras"
)

best_model_path = os.path.join(
    MODEL_DIR,
    "arecanut_fusion_model_best.keras"
)

history_path = os.path.join(
    RESULTS_DIR,
    "training_history.npy"
)

callbacks = [

    keras.callbacks.ModelCheckpoint(
        best_model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    )
]


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 70)
print("STARTING MODEL TRAINING")
print("=" * 70)

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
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

model.save(model_path)

print("\nFinal model saved to:")
print(model_path)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

np.save(
    history_path,
    history.history,
    allow_pickle=True
)

print("Training history saved to:")
print(history_path)


# ============================================================
# TRAINING SUMMARY
# ============================================================

best_epoch = np.argmax(
    history.history["val_accuracy"]
) + 1

best_val_accuracy = max(
    history.history["val_accuracy"]
)

best_train_accuracy = (
    history.history["accuracy"][best_epoch - 1]
)

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE")
print("=" * 70)

print(f"Best Epoch          : {best_epoch}")
print(f"Training Accuracy   : {best_train_accuracy:.4f}")
print(f"Validation Accuracy : {best_val_accuracy:.4f}")

print("\nModels created:")
print(f"Final model : {model_path}")
print(f"Best model  : {best_model_path}")

print("\n" + "=" * 70)
print("READY FOR MODEL EVALUATION")
print("=" * 70)

