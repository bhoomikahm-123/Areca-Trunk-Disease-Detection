#training/verify_dataset.py
from pathlib import Path
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset/raw")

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
# CHECK IMAGE
# ============================================================

def check_image(image_path):
    """
    Check whether an image can be opened successfully.
    """

    try:
        with Image.open(image_path) as image:
            image.verify()

        return True

    except Exception:
        return False


# ============================================================
# FIND IMAGES RECURSIVELY
# ============================================================

def find_images(class_path):
    """
    Find all images inside a class folder,
    including images stored inside nested folders.
    """

    image_files = []

    for file in class_path.rglob("*"):

        if (
            file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        ):
            image_files.append(file)

    return sorted(image_files)


# ============================================================
# DATASET VERIFICATION
# ============================================================

def analyze_dataset():

    print("=" * 70)
    print("ARECANUT AI - DATASET VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Check dataset directory
    # --------------------------------------------------------

    if not DATASET_PATH.exists():

        print("\nERROR: Dataset folder not found.")

        print(
            "Expected location:",
            DATASET_PATH.resolve()
        )

        return

    total_files = 0
    total_valid = 0
    total_invalid = 0

    class_counts = {}

    # --------------------------------------------------------
    # Process each class
    # --------------------------------------------------------

    for class_name in CLASS_NAMES:

        class_path = DATASET_PATH / class_name

        print("\n" + "-" * 70)
        print(f"CLASS: {class_name}")
        print("-" * 70)

        if not class_path.exists():

            print("ERROR: Class folder not found.")

            class_counts[class_name] = 0

            continue

        # IMPORTANT:
        # rglob searches inside nested folders too.

        image_files = find_images(class_path)

        valid_count = 0
        invalid_count = 0

        # ----------------------------------------------------
        # Validate images
        # ----------------------------------------------------

        for image_path in image_files:

            if check_image(image_path):

                valid_count += 1

            else:

                invalid_count += 1

                print(
                    f"INVALID IMAGE: "
                    f"{image_path}"
                )

        # ----------------------------------------------------
        # Update totals
        # ----------------------------------------------------

        total_files += len(image_files)

        total_valid += valid_count

        total_invalid += invalid_count

        class_counts[class_name] = valid_count

        print(
            f"Total image files : "
            f"{len(image_files)}"
        )

        print(
            f"Valid images      : "
            f"{valid_count}"
        )

        print(
            f"Invalid images    : "
            f"{invalid_count}"
        )

    # ========================================================
    # DATASET SUMMARY
    # ========================================================

    print("\n")

    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    for class_name in CLASS_NAMES:

        print(
            f"{class_name:<20}: "
            f"{class_counts[class_name]}"
        )

    print("-" * 70)

    print(
        f"{'Total files':<20}: "
        f"{total_files}"
    )

    print(
        f"{'Valid images':<20}: "
        f"{total_valid}"
    )

    print(
        f"{'Invalid images':<20}: "
        f"{total_invalid}"
    )

    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    if total_valid > 0:

        print("\n")

        print("=" * 70)
        print("CLASS DISTRIBUTION")
        print("=" * 70)

        for class_name in CLASS_NAMES:

            count = class_counts[class_name]

            percentage = (
                count / total_valid
            ) * 100

            print(
                f"{class_name:<20}: "
                f"{count:>5} images "
                f"({percentage:>6.2f}%)"
            )

    # ========================================================
    # CLASS IMBALANCE
    # ========================================================

    non_zero_counts = [
        count
        for count in class_counts.values()
        if count > 0
    ]

    if len(non_zero_counts) > 1:

        largest_class = max(non_zero_counts)

        smallest_class = min(non_zero_counts)

        imbalance_ratio = (
            largest_class / smallest_class
        )

        print("\n")

        print("=" * 70)
        print("CLASS BALANCE")
        print("=" * 70)

        print(
            f"Largest class  : "
            f"{largest_class}"
        )

        print(
            f"Smallest class : "
            f"{smallest_class}"
        )

        print(
            f"Imbalance ratio: "
            f"{imbalance_ratio:.2f}:1"
        )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    print("\n")

    print("=" * 70)

    if total_valid == 0:

        print(
            "STATUS: "
            "NO VALID IMAGES FOUND."
        )

    elif total_invalid > 0:

        print(
            "STATUS: "
            "INVALID IMAGES FOUND. "
            "DATASET NEEDS ATTENTION."
        )

    else:

        print(
            "STATUS: "
            "DATASET VERIFICATION SUCCESSFUL."
        )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    analyze_dataset()