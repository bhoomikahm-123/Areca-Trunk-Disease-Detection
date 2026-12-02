#split_dataset.py
from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

RAW_DATASET = Path("dataset/raw")

OUTPUT_DATASET = Path("dataset")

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

# Dataset split
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

# Fixed seed makes the split reproducible
RANDOM_STATE = 42


# ============================================================
# FIND ALL IMAGES
# ============================================================

def find_images(class_path):
    """
    Find all image files recursively.

    This is important because the current dataset contains
    nested folders.
    """

    images = []

    for file in class_path.rglob("*"):

        if (
            file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        ):
            images.append(file)

    return sorted(images)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_directories():

    # Remove previous split dataset
    # so that repeated execution does not
    # create duplicate copies.
    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        split_folder = (
            OUTPUT_DATASET / split_name
        )

        if split_folder.exists():

            print(
                f"Removing previous split: "
                f"{split_folder}"
            )

            shutil.rmtree(split_folder)

    # Create fresh directories
    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        for class_name in CLASS_NAMES:

            folder = (
                OUTPUT_DATASET
                / split_name
                / class_name
            )

            folder.mkdir(
                parents=True,
                exist_ok=True
            )


# ============================================================
# CHECK SPLIT RATIOS
# ============================================================

def validate_ratios():

    total = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total - 1.0) > 0.0001:

        raise ValueError(
            "Train, validation and test ratios "
            "must add up to 1.0"
        )


# ============================================================
# COPY FILES
# ============================================================

def copy_files(files, destination):

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    for source_file in files:

        destination_file = (
            destination
            / source_file.name
        )

        # Prevent accidental overwriting if two files
        # have the same name inside nested folders.
        if destination_file.exists():

            stem = source_file.stem
            suffix = source_file.suffix

            counter = 1

            while destination_file.exists():

                destination_file = (
                    destination
                    / f"{stem}_{counter}{suffix}"
                )

                counter += 1

        shutil.copy2(
            source_file,
            destination_file
        )


# ============================================================
# SPLIT ONE CLASS
# ============================================================

def split_class(class_name):

    class_path = RAW_DATASET / class_name

    if not class_path.exists():

        raise FileNotFoundError(
            f"Class folder not found: "
            f"{class_path}"
        )

    images = find_images(class_path)

    if len(images) < 3:

        raise ValueError(
            f"Class '{class_name}' has only "
            f"{len(images)} images. "
            f"At least 3 images are required "
            f"for train/validation/test splitting."
        )

    # --------------------------------------------------------
    # First split:
    #
    # 80% train
    # 20% temporary
    # --------------------------------------------------------

    train_files, temporary_files = train_test_split(
        images,
        test_size=(
            VALIDATION_RATIO
            + TEST_RATIO
        ),
        random_state=RANDOM_STATE,
        shuffle=True
    )

    # --------------------------------------------------------
    # Second split:
    #
    # Temporary 20%
    #       ↓
    # 10% validation
    # 10% test
    #
    # Therefore the temporary set is divided 50/50.
    # --------------------------------------------------------

    validation_files, test_files = train_test_split(
        temporary_files,
        test_size=0.5,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    # --------------------------------------------------------
    # Destination folders
    # --------------------------------------------------------

    train_destination = (
        OUTPUT_DATASET
        / "train"
        / class_name
    )

    validation_destination = (
        OUTPUT_DATASET
        / "validation"
        / class_name
    )

    test_destination = (
        OUTPUT_DATASET
        / "test"
        / class_name
    )

    # --------------------------------------------------------
    # Copy files
    # --------------------------------------------------------

    copy_files(
        train_files,
        train_destination
    )

    copy_files(
        validation_files,
        validation_destination
    )

    copy_files(
        test_files,
        test_destination
    )

    return (
        len(train_files),
        len(validation_files),
        len(test_files)
    )


# ============================================================
# VERIFY OUTPUT
# ============================================================

def count_output_images():

    results = {}

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        results[split_name] = {}

        for class_name in CLASS_NAMES:

            folder = (
                OUTPUT_DATASET
                / split_name
                / class_name
            )

            if not folder.exists():

                count = 0

            else:

                count = sum(
                    1
                    for file in folder.rglob("*")
                    if (
                        file.is_file()
                        and file.suffix.lower()
                        in VALID_EXTENSIONS
                    )
                )

            results[split_name][class_name] = count

    return results


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(results):

    print("\n")
    print("=" * 75)
    print("DATASET SPLIT RESULTS")
    print("=" * 75)

    print(
        f"{'Split':<15}"
        f"{'Healthy':>12}"
        f"{'Stem Bleeding':>18}"
        f"{'Stem Cracking':>18}"
        f"{'Total':>12}"
    )

    print("-" * 75)

    grand_total = 0

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        healthy = results[split_name]["Healthy"]

        bleeding = results[
            split_name
        ]["Stem_Bleeding"]

        cracking = results[
            split_name
        ]["Stem_Cracking"]

        total = (
            healthy
            + bleeding
            + cracking
        )

        grand_total += total

        print(
            f"{split_name:<15}"
            f"{healthy:>12}"
            f"{bleeding:>18}"
            f"{cracking:>18}"
            f"{total:>12}"
        )

    print("-" * 75)

    print(
        f"{'TOTAL':<15}"
        f"{'':>12}"
        f"{'':>18}"
        f"{'':>18}"
        f"{grand_total:>12}"
    )


# ============================================================
# VERIFY TOTALS
# ============================================================

def verify_totals(results):

    raw_total = 0
    split_total = 0

    # Count original dataset

    for class_name in CLASS_NAMES:

        class_path = (
            RAW_DATASET
            / class_name
        )

        raw_total += len(
            find_images(class_path)
        )

    # Count split dataset

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        for class_name in CLASS_NAMES:

            split_total += results[
                split_name
            ][class_name]

    print("\n")
    print("=" * 75)
    print("DATASET INTEGRITY CHECK")
    print("=" * 75)

    print(
        f"Original images : {raw_total}"
    )

    print(
        f"Split images    : {split_total}"
    )

    if raw_total == split_total:

        print(
            "\nSUCCESS: "
            "All original images are represented "
            "in the train/validation/test sets."
        )

    else:

        print(
            "\nERROR: "
            "Image count mismatch."
        )

        raise RuntimeError(
            "Dataset split integrity check failed."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("ARECANUT AI - DATASET SPLITTING")
    print("=" * 75)

    validate_ratios()

    print("\nSplit configuration:")
    print(f"Training     : {TRAIN_RATIO * 100:.0f}%")
    print(f"Validation   : {VALIDATION_RATIO * 100:.0f}%")
    print(f"Testing      : {TEST_RATIO * 100:.0f}%")
    print(f"Random seed  : {RANDOM_STATE}")

    # --------------------------------------------------------
    # Create folders
    # --------------------------------------------------------

    create_output_directories()

    # --------------------------------------------------------
    # Split each class
    # --------------------------------------------------------

    print("\n")
    print("Splitting dataset...")

    for class_name in CLASS_NAMES:

        train_count, validation_count, test_count = (
            split_class(class_name)
        )

        print(
            f"\n{class_name}:"
        )

        print(
            f"  Training   : "
            f"{train_count}"
        )

        print(
            f"  Validation : "
            f"{validation_count}"
        )

        print(
            f"  Testing    : "
            f"{test_count}"
        )

    # --------------------------------------------------------
    # Verify
    # --------------------------------------------------------

    results = count_output_images()

    print_results(results)

    verify_totals(results)

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print("\n")
    print("=" * 75)
    print("DATASET SPLITTING COMPLETE")
    print("=" * 75)

    print(
        "\nDataset locations:"
    )

    print(
        "Training   : dataset/train/"
    )

    print(
        "Validation : dataset/validation/"
    )

    print(
        "Testing    : dataset/test/"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Augmentation will be applied ONLY "
        "to the training set."
    )

    print(
        "Validation and test images will remain "
        "untouched."
    )

    print("=" * 75)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()