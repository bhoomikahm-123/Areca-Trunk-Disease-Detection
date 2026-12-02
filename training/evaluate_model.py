
import os
import numpy as np
import tensorflow as tf

from tensorflow import keras

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = os.path.join(
    "models",
    "arecanut_fusion_model_best.keras"
)

TEST_PATH = os.path.join(
    "dataset",
    "prepared",
    "test_prepared.npz"
)

RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

test_data = np.load(TEST_PATH)

X_test = test_data["X"].astype(np.float32)
y_test = test_data["y"].astype(np.int32)

print(f"X_test : {X_test.shape}")
print(f"y_test : {y_test.shape}")


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

model = keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING MODEL ON TEST DATA")
print("=" * 70)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_test,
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
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 70)
print("OVERALL PERFORMANCE")
print("=" * 70)

print(f"Accuracy  : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
print(f"Precision : {precision:.4f}  ({precision * 100:.2f}%)")
print(f"Recall    : {recall:.4f}  ({recall * 100:.2f}%)")
print(f"F1-Score  : {f1:.4f}  ({f1 * 100:.2f}%)")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    y_pred,
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)


report_path = os.path.join(
    RESULTS_DIR,
    "classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "ARECANUT TRUNK DISEASE CLASSIFICATION\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Test Accuracy : {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Precision     : {precision * 100:.2f}%\n"
    )

    file.write(
        f"Recall        : {recall * 100:.2f}%\n"
    )

    file.write(
        f"F1-Score      : {f1 * 100:.2f}%\n\n"
    )

    file.write(
        report
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(cm)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(7, 6))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Arecanut Trunk Disease - Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    len(CLASS_NAMES)
)

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=45,
    ha="right"
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

# Add values inside matrix
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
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
    "confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_path = os.path.join(
    RESULTS_DIR,
    "test_predictions.csv"
)

prediction_data = np.column_stack(
    (
        y_test,
        y_pred,
        np.max(probabilities, axis=1)
    )
)

np.savetxt(
    prediction_path,
    prediction_data,
    delimiter=",",
    header="actual_label,predicted_label,confidence",
    comments="",
    fmt=["%d", "%d", "%.6f"]
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL EVALUATION COMPLETE")
print("=" * 70)

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

print("\nResults saved:")

print(f"Classification report : {report_path}")
print(f"Confusion matrix      : {cm_path}")
print(f"Test predictions      : {prediction_path}")

print("\n" + "=" * 70)
print("READY FOR PERFORMANCE ANALYSIS")
print("=" * 70)

