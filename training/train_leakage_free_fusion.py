#train_leakage_free_fusion.py
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = r"dataset\prepared_leakage_free\train_prepared.npz"
VAL_FILE   = r"dataset\prepared_leakage_free\validation_prepared.npz"

MODEL_DIR = r"models"
MODEL_FILE = os.path.join(
    MODEL_DIR,
    "arecanut_fusion_model_leakage_free.keras"
)

os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 70)
print("ARECANUT AI - LEAKAGE-FREE FUSION MODEL TRAINING")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading prepared datasets...")

train = np.load(TRAIN_FILE)
val = np.load(VAL_FILE)

X_train = train["X"]
y_train = train["y"]

X_val = val["X"]
y_val = val["y"]

print(f"Train      : {X_train.shape}")
print(f"Validation : {X_val.shape}")

# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("DATA VALIDATION")
print("=" * 70)

if X_train.shape[1] != 2064:
    raise ValueError(
        f"Expected 2064 features, found {X_train.shape[1]}"
    )

if X_val.shape[1] != 2064:
    raise ValueError(
        f"Expected 2064 features, found {X_val.shape[1]}"
    )

if len(X_train) != len(y_train):
    raise ValueError("Training X/y size mismatch")

if len(X_val) != len(y_val):
    raise ValueError("Validation X/y size mismatch")

print("Feature count : 2064 PASSED")
print("Training data : PASSED")
print("Validation data: PASSED")

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nTraining class distribution:")

classes, counts = np.unique(y_train, return_counts=True)

for c, count in zip(classes, counts):
    print(f"Class {c}: {count}")

print("\nValidation class distribution:")

classes_val, counts_val = np.unique(y_val, return_counts=True)

for c, count in zip(classes_val, counts_val):
    print(f"Class {c}: {count}")

# ============================================================
# CLASS WEIGHTS
# ============================================================

total = len(y_train)
num_classes = 3

class_weights = {}

for c in range(num_classes):
    count = np.sum(y_train == c)

    if count > 0:
        class_weights[c] = total / (num_classes * count)

print("\nClass weights:")
print(class_weights)

# ============================================================
# BUILD FUSION CLASSIFIER
# ============================================================

print("\n" + "=" * 70)
print("BUILDING LEAKAGE-FREE FUSION CLASSIFIER")
print("=" * 70)

model = keras.Sequential([
    layers.Input(shape=(2064,)),

    layers.Dense(512, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.40),

    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.30),

    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.25),

    layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ============================================================
# CALLBACKS
# ============================================================

checkpoint = callbacks.ModelCheckpoint(
    MODEL_FILE,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-7,
    verbose=1
)

# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING LEAKAGE-FREE FUSION MODEL")
print("=" * 70)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ],
    verbose=1
)

# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_file = os.path.join(
    MODEL_DIR,
    "leakage_free_training_history.npz"
)

np.savez(
    history_file,
    **history.history
)

# ============================================================
# FINAL INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE-FREE TRAINING COMPLETE")
print("=" * 70)

best_val_accuracy = max(history.history["val_accuracy"])
best_val_loss = min(history.history["val_loss"])

print(f"\nBest validation accuracy : {best_val_accuracy:.4f}")
print(f"Best validation accuracy : {best_val_accuracy * 100:.2f}%")

print(f"Best validation loss     : {best_val_loss:.4f}")

print("\nSaved model:")
print(MODEL_FILE)

print("\nSaved training history:")
print(history_file)

print("\nNEXT STEP:")
print("Evaluate the saved model ONLY on the leakage-free test dataset.")
print("=" * 70)