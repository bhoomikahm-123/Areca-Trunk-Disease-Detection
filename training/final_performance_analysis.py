import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

HISTORY_FILE = os.path.join(
    "results",
    "leakage_free_training_history.npy"
)

OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD TRAINING HISTORY
# ============================================================

print("=" * 70)
print("FINAL PERFORMANCE ANALYSIS")
print("=" * 70)

if not os.path.exists(HISTORY_FILE):
    raise FileNotFoundError(
        f"Training history not found:\n{HISTORY_FILE}"
    )

history = np.load(
    HISTORY_FILE,
    allow_pickle=True
).item()

train_accuracy = history["accuracy"]
val_accuracy = history["val_accuracy"]

train_loss = history["loss"]
val_loss = history["val_loss"]


# ============================================================
# FIND BEST EPOCH
# ============================================================

best_epoch = np.argmax(val_accuracy) + 1
best_val_accuracy = max(val_accuracy)
best_train_accuracy = train_accuracy[best_epoch - 1]

accuracy_gap = (
    best_train_accuracy - best_val_accuracy
)


# ============================================================
# PRINT TRAINING SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TRAINING / VALIDATION PERFORMANCE")
print("=" * 70)

print(f"Total epochs completed : {len(train_accuracy)}")
print(f"Best epoch             : {best_epoch}")
print(
    f"Best training accuracy : "
    f"{best_train_accuracy * 100:.2f}%"
)
print(
    f"Best validation accuracy : "
    f"{best_val_accuracy * 100:.2f}%"
)
print(
    f"Accuracy gap            : "
    f"{accuracy_gap * 100:.2f} percentage points"
)


# ============================================================
# OVERFITTING CHECK
# ============================================================

print("\n" + "=" * 70)
print("OVERFITTING ANALYSIS")
print("=" * 70)

if accuracy_gap > 0.05:
    print(
        "WARNING: Training-validation accuracy gap "
        "is greater than 5 percentage points."
    )
    print(
        "This may indicate overfitting."
    )
else:
    print(
        "Training-validation accuracy gap is "
        "within 5 percentage points."
    )
    print(
        "No large accuracy-gap indication of overfitting."
    )


# ============================================================
# PLOT ACCURACY
# ============================================================

plt.figure(figsize=(10, 6))

epochs = range(1, len(train_accuracy) + 1)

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

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(
    "Leakage-Free Model Training and Validation Accuracy"
)

plt.legend()
plt.grid(True)

accuracy_plot = os.path.join(
    OUTPUT_DIR,
    "leakage_free_training_validation_accuracy.png"
)

plt.savefig(
    accuracy_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# PLOT LOSS
# ============================================================

plt.figure(figsize=(10, 6))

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

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(
    "Leakage-Free Model Training and Validation Loss"
)

plt.legend()
plt.grid(True)

loss_plot = os.path.join(
    OUTPUT_DIR,
    "leakage_free_training_validation_loss.png"
)

plt.savefig(
    loss_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# FINAL GENERALIZATION RESULTS
# ============================================================

internal_test_accuracy = 98.46
external_accuracy = 95.80

difference = (
    internal_test_accuracy -
    external_accuracy
)


print("\n" + "=" * 70)
print("GENERALIZATION PERFORMANCE")
print("=" * 70)

print(
    f"Leakage-free internal test : "
    f"{internal_test_accuracy:.2f}%"
)

print(
    f"External test              : "
    f"{external_accuracy:.2f}%"
)

print(
    f"Performance difference     : "
    f"{difference:.2f} percentage points"
)


# ============================================================
# GENERALIZATION INTERPRETATION
# ============================================================

print("\n" + "=" * 70)
print("GENERALIZATION INTERPRETATION")
print("=" * 70)

if difference <= 5:
    print(
        "The external performance drop is within "
        "5 percentage points."
    )
    print(
        "This indicates good generalization from "
        "the internal test set to the external dataset."
    )
else:
    print(
        "The external performance drop exceeds "
        "5 percentage points."
    )
    print(
        "Further robustness investigation is recommended."
    )


# ============================================================
# SAVE FINAL REPORT
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "final_performance_analysis.txt"
)

with open(report_file, "w") as f:

    f.write(
        "ARECANUT AI - FINAL PERFORMANCE ANALYSIS\n"
    )

    f.write("=" * 70 + "\n\n")

    f.write("TRAINING / VALIDATION PERFORMANCE\n")
    f.write("-" * 70 + "\n")

    f.write(
        f"Total epochs completed : "
        f"{len(train_accuracy)}\n"
    )

    f.write(
        f"Best epoch             : "
        f"{best_epoch}\n"
    )

    f.write(
        f"Best training accuracy : "
        f"{best_train_accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Best validation accuracy : "
        f"{best_val_accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Accuracy gap : "
        f"{accuracy_gap * 100:.2f} percentage points\n\n"
    )

    f.write("OVERFITTING ANALYSIS\n")
    f.write("-" * 70 + "\n")

    if accuracy_gap > 0.05:
        f.write(
            "Potential overfitting indicated by "
            "training-validation accuracy gap.\n"
        )
    else:
        f.write(
            "No large training-validation accuracy "
            "gap detected.\n"
        )

    f.write("\nGENERALIZATION PERFORMANCE\n")
    f.write("-" * 70 + "\n")

    f.write(
        f"Leakage-free internal test accuracy : "
        f"{internal_test_accuracy:.2f}%\n"
    )

    f.write(
        f"External test accuracy              : "
        f"{external_accuracy:.2f}%\n"
    )

    f.write(
        f"Performance difference              : "
        f"{difference:.2f} percentage points\n\n"
    )

    f.write("CONCLUSION\n")
    f.write("-" * 70 + "\n")

    if difference <= 5:
        f.write(
            "The model demonstrates good generalization "
            "from the leakage-free internal test set "
            "to the external dataset.\n"
        )
    else:
        f.write(
            "The external performance drop suggests "
            "that additional robustness analysis is required.\n"
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FINAL PERFORMANCE ANALYSIS COMPLETE")
print("=" * 70)

print("\nGenerated files:")

print(
    "1. results\\"
    "leakage_free_training_validation_accuracy.png"
)

print(
    "2. results\\"
    "leakage_free_training_validation_loss.png"
)

print(
    "3. results\\"
    "final_performance_analysis.txt"
)

print("\nNext step: GRAD-CAM / EXPLAINABLE AI")
print("=" * 70)