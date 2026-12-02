#training/analyze_dataset.py
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset/raw")
RESULTS_PATH = Path("results")

CLASS_NAMES = [
    "Healthy",
    "Stem_Bleeding",
    "Stem_Cracking"
]

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# FIND IMAGES
# ============================================================

def find_images(class_path):

    return sorted(
        [
            file
            for file in class_path.rglob("*")
            if file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        ]
    )


# ============================================================
# ANALYZE DATASET
# ============================================================

def analyze_dataset():

    print("=" * 70)
    print("ARECANUT AI - DATASET ANALYSIS")
    print("=" * 70)

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    all_widths = []
    all_heights = []

    image_modes = Counter()

    class_counts = {}

    total_images = 0

    # --------------------------------------------------------
    # Analyze each class
    # --------------------------------------------------------

    for class_name in CLASS_NAMES:

        class_path = DATASET_PATH / class_name

        if not class_path.exists():

            print(
                f"\nERROR: "
                f"{class_path} does not exist."
            )

            continue

        image_files = find_images(class_path)

        class_counts[class_name] = len(image_files)

        total_images += len(image_files)

        print("\n" + "-" * 70)
        print(f"CLASS: {class_name}")
        print("-" * 70)

        print(
            f"Number of images: "
            f"{len(image_files)}"
        )

        # ----------------------------------------------------
        # Analyze images
        # ----------------------------------------------------

        for image_path in image_files:

            try:

                with Image.open(image_path) as image:

                    width, height = image.size

                    all_widths.append(width)
                    all_heights.append(height)

                    image_modes[image.mode] += 1

            except Exception as error:

                print(
                    f"Could not analyze "
                    f"{image_path.name}: {error}"
                )

    # ========================================================
    # DATASET SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Total images: {total_images}"
    )

    # --------------------------------------------------------
    # Dimensions
    # --------------------------------------------------------

    if all_widths and all_heights:

        print("\nIMAGE DIMENSIONS")
        print("-" * 70)

        print(
            f"Minimum width  : "
            f"{min(all_widths)} px"
        )

        print(
            f"Maximum width  : "
            f"{max(all_widths)} px"
        )

        print(
            f"Average width  : "
            f"{np.mean(all_widths):.2f} px"
        )

        print(
            f"Minimum height : "
            f"{min(all_heights)} px"
        )

        print(
            f"Maximum height : "
            f"{max(all_heights)} px"
        )

        print(
            f"Average height : "
            f"{np.mean(all_heights):.2f} px"
        )

    # --------------------------------------------------------
    # Image modes
    # --------------------------------------------------------

    print("\nIMAGE COLOR MODES")
    print("-" * 70)

    for mode, count in image_modes.items():

        print(
            f"{mode:<10}: "
            f"{count} images"
        )

    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)

    for class_name in CLASS_NAMES:

        count = class_counts.get(
            class_name,
            0
        )

        percentage = (
            count / total_images * 100
            if total_images > 0
            else 0
        )

        print(
            f"{class_name:<20}: "
            f"{count:>5} "
            f"({percentage:>6.2f}%)"
        )

    # ========================================================
    # CREATE CLASS DISTRIBUTION GRAPH
    # ========================================================

    labels = [
        class_name.replace("_", " ")
        for class_name in CLASS_NAMES
    ]

    values = [
        class_counts.get(
            class_name,
            0
        )
        for class_name in CLASS_NAMES
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        values
    )

    plt.title(
        "Arecanut Trunk Disease Dataset Distribution"
    )

    plt.xlabel("Class")

    plt.ylabel("Number of Images")

    plt.xticks(
        rotation=10
    )

    plt.tight_layout()

    graph_path = (
        RESULTS_PATH
        / "class_distribution.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.close()

    print("\n")
    print("=" * 70)
    print("RESULT FILE")
    print("=" * 70)

    print(
        f"Class distribution graph saved to:"
    )

    print(
        graph_path
    )

    print("\n")
    print("=" * 70)
    print("DATASET ANALYSIS COMPLETE")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    analyze_dataset()