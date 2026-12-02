
import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

HISTORY_FILE = os.path.join(
    "results",
    "training_history.npy"
)

RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD TRAINING HISTORY
# ============================================================

print("=" * 70)
print("LOADING TRAINING HISTORY")
print("=" * 70)

if not os.path.exists(HISTORY_FILE):
    raise FileNotFoundError(
        f"Training history not found: {HISTORY_FILE}"
    )

history = np.load(
    HISTORY_FILE,
    allow_pickle=True
).item()

print("Training history loaded successfully.")

print("\nAvailable history values:")
for key in history.keys():
    print(f"- {key}")


# ============================================================
# GET VALUES
# ============================================================

train_accuracy = history["accuracy"]
val_accuracy = history["val_accuracy"]

train_loss = history["loss"]
val_loss = history["val_loss"]

epochs = range(1, len(train_accuracy) + 1)


# ============================================================
# TRAINING ACCURACY GRAPH
# ============================================================

print("\nCreating training accuracy graph...")

plt.figure(figsize=(8, 6))

plt.plot(
    epochs,
    train_accuracy,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    label="Validation Accuracy"
)

plt.title(
    "Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

accuracy_path = os.path.join(
    RESULTS_DIR,
    "training_accuracy.png"
)

plt.savefig(
    accuracy_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {accuracy_path}")


# ============================================================
# TRAINING LOSS GRAPH
# ============================================================

print("Creating training loss graph...")

plt.figure(figsize=(8, 6))

plt.plot(
    epochs,
    train_loss,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    label="Validation Loss"
)

plt.title(
    "Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.grid(True)

loss_path = os.path.join(
    RESULTS_DIR,
    "training_loss.png"
)

plt.savefig(
    loss_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {loss_path}")


# ============================================================
# BEST EPOCH INFORMATION
# ============================================================

best_epoch = np.argmax(val_accuracy) + 1

best_train_accuracy = train_accuracy[best_epoch - 1]
best_val_accuracy = val_accuracy[best_epoch - 1]

print("\n" + "=" * 70)
print("TRAINING PERFORMANCE SUMMARY")
print("=" * 70)

print(f"Total epochs completed : {len(train_accuracy)}")
print(f"Best epoch             : {best_epoch}")
print(
    f"Training accuracy      : "
    f"{best_train_accuracy * 100:.2f}%"
)
print(
    f"Validation accuracy    : "
    f"{best_val_accuracy * 100:.2f}%"
)

print("\nGraphs created:")
print(f"1. {accuracy_path}")
print(f"2. {loss_path}")

print("\n" + "=" * 70)
print("PERFORMANCE ANALYSIS COMPLETE")
print("=" * 70)

