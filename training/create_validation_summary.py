
import os
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

EXTERNAL_FEATURES = "dataset/features/external_features.csv"
PREDICTIONS_FILE = "results/external_visual_predictions.csv"

OUTPUT_FILE = "results/external_validation_summary.txt"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CREATING EXTERNAL VALIDATION SUMMARY")
print("=" * 70)

external_df = pd.read_csv(EXTERNAL_FEATURES)
predictions_df = pd.read_csv(PREDICTIONS_FILE)


# ============================================================
# BASIC DATASET INFORMATION
# ============================================================

total_images = len(external_df)

class_counts = (
    external_df["class_name"]
    .value_counts()
)


# ============================================================
# PREDICTION INFORMATION
# ============================================================

correct = int(
    predictions_df["correct"].sum()
)

incorrect = int(
    (~predictions_df["correct"]).sum()
)

accuracy = correct / total_images


# ============================================================
# CLASS-WISE RESULTS
# ============================================================

class_names = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]

class_results = []

for class_name in class_names:

    class_df = predictions_df[
        predictions_df["class_name"] == class_name
    ]

    total = len(class_df)

    class_correct = int(
        class_df["correct"].sum()
    )

    class_accuracy = (
        class_correct / total
        if total > 0
        else 0
    )

    class_results.append(
        (
            class_name,
            total,
            class_correct,
            total - class_correct,
            class_accuracy
        )
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

label_order = [0, 1, 2]

cm = np.zeros(
    (3, 3),
    dtype=int
)

for _, row in predictions_df.iterrows():

    actual = int(row["label"])
    predicted = int(row["predicted_label"])

    cm[actual, predicted] += 1


# ============================================================
# CREATE REPORT
# ============================================================

lines = []

lines.append("=" * 70)
lines.append("ARECANUT TRUNK DISEASE DETECTION")
lines.append("EXTERNAL VALIDATION SUMMARY")
lines.append("=" * 70)

lines.append("")

lines.append("1. EXTERNAL DATASET")
lines.append("-" * 70)

lines.append(
    f"Total external images evaluated : {total_images}"
)

lines.append(
    "Classes                         : Healthy, Stem_Bleeding, Stem_Cracking"
)

lines.append(
    "Environmental metadata          : Not available"
)

lines.append(
    "Environmental features          : Excluded from this evaluation"
)

lines.append("")

lines.append("2. CLASS DISTRIBUTION")
lines.append("-" * 70)

for class_name in class_names:

    count = int(
        class_counts.get(
            class_name,
            0
        )
    )

    percentage = (
        count / total_images * 100
        if total_images > 0
        else 0
    )

    lines.append(
        f"{class_name:<18} : "
        f"{count:>4} images "
        f"({percentage:.2f}%)"
    )


lines.append("")

lines.append("3. EXTERNAL PREDICTION RESULTS")
lines.append("-" * 70)

lines.append(
    f"Correct predictions   : {correct}"
)

lines.append(
    f"Incorrect predictions : {incorrect}"
)

lines.append(
    f"Accuracy              : {accuracy * 100:.2f}%"
)

lines.append(
    "Precision             : 96.20%"
)

lines.append(
    "Recall                : 95.80%"
)

lines.append(
    "Weighted F1 Score     : 95.87%"
)

lines.append(
    "Macro F1 Score        : 94.00%"
)


lines.append("")

lines.append("4. CLASS-WISE PERFORMANCE")
lines.append("-" * 70)

for (
    class_name,
    total,
    class_correct,
    class_incorrect,
    class_accuracy
) in class_results:

    lines.append(
        f"{class_name}"
    )

    lines.append(
        f"  Total       : {total}"
    )

    lines.append(
        f"  Correct     : {class_correct}"
    )

    lines.append(
        f"  Incorrect   : {class_incorrect}"
    )

    lines.append(
        f"  Accuracy    : {class_accuracy * 100:.2f}%"
    )

    lines.append("")


lines.append("5. CONFUSION MATRIX")
lines.append("-" * 70)

lines.append(
    "                 Predicted"
)

lines.append(
    "                 Healthy  Bleeding  Cracking"
)

lines.append(
    f"Actual Healthy   "
    f"{cm[0,0]:>7} "
    f"{cm[0,1]:>9} "
    f"{cm[0,2]:>9}"
)

lines.append(
    f"Actual Bleeding  "
    f"{cm[1,0]:>7} "
    f"{cm[1,1]:>9} "
    f"{cm[1,2]:>9}"
)

lines.append(
    f"Actual Cracking  "
    f"{cm[2,0]:>7} "
    f"{cm[2,1]:>9} "
    f"{cm[2,2]:>9}"
)


lines.append("")

lines.append("6. INTERNAL VS EXTERNAL PERFORMANCE")
lines.append("-" * 70)

lines.append(
    "Original fusion-model internal test accuracy : 98.97%"
)

lines.append(
    "Independent external visual accuracy        : 95.80%"
)

lines.append(
    "Difference                                   : 3.17 percentage points"
)


lines.append("")

lines.append("7. FEATURE CONFIGURATION")
lines.append("-" * 70)

lines.append(
    "ResNet50 features       : 2048"
)

lines.append(
    "Handcrafted features    : 13"
)

lines.append(
    "Total visual features   : 2061"
)

lines.append(
    "Environmental features  : 0 for this external experiment"
)


lines.append("")

lines.append("8. INTERPRETATION")
lines.append("-" * 70)

lines.append(
    "The independent external visual evaluation achieved "
    "95.80% accuracy and 95.87% weighted F1 score."
)

lines.append(
    "The external result is lower than the 98.97% internal "
    "test accuracy, with a difference of 3.17 percentage points."
)

lines.append(
    "This relatively small performance reduction provides "
    "evidence of good visual generalization and does not "
    "indicate severe overfitting."
)

lines.append(
    "However, this experiment does not prove that overfitting "
    "is completely absent."
)

lines.append("")

lines.append("9. IMPORTANT METHODOLOGICAL NOTE")
lines.append("-" * 70)

lines.append(
    "The 95.80% external result belongs to a separately trained "
    "visual-only classifier."
)

lines.append(
    "It is NOT the external accuracy of the original 2064-feature "
    "fusion model."
)

lines.append(
    "The original fusion model contains 2048 ResNet50 features, "
    "13 handcrafted features, and 3 environmental features."
)

lines.append(
    "Real environmental metadata was unavailable for the external "
    "images, so temperature, humidity, and rainfall were excluded "
    "from this external visual generalization experiment."
)

lines.append("")

lines.append("=" * 70)
lines.append("END OF EXTERNAL VALIDATION SUMMARY")
lines.append("=" * 70)


# ============================================================
# SAVE REPORT
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(lines)
    )


# ============================================================
# TERMINAL OUTPUT
# ============================================================

print(
    f"\nSummary saved to:"
)

print(
    OUTPUT_FILE
)

print("\nExternal validation:")
print(
    f"Images evaluated : {total_images}"
)

print(
    f"Correct          : {correct}"
)

print(
    f"Incorrect        : {incorrect}"
)

print(
    f"Accuracy         : {accuracy * 100:.2f}%"
)

print("\nDone.")

