#training/check_near_duplicates.py
import os
from pathlib import Path

from PIL import Image
import imagehash


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("dataset/leakage_free")

TRAIN_DIR = BASE_DIR / "train"
VALIDATION_DIR = BASE_DIR / "validation"
TEST_DIR = BASE_DIR / "test"

OUTPUT_FILE = Path(
    "results/leakage_free_near_duplicate_matches.txt"
)

# pHash Hamming distance
#
# 0     = visually identical hash
# 1-3   = extremely similar
# 4-6   = potentially similar
#
# All matches are reported for manual review.
HASH_DISTANCE_THRESHOLD = 6


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}


# ============================================================
# GET IMAGES
# ============================================================

def get_images(folder):
    """Return all image files recursively."""

    images = []

    for path in folder.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            images.append(path)

    return sorted(images)


# ============================================================
# CALCULATE PERCEPTUAL HASH
# ============================================================

def calculate_hash(image_path):

    try:

        with Image.open(image_path) as img:

            img = img.convert("RGB")

            return imagehash.phash(img)

    except Exception as e:

        print(
            f"WARNING: Could not process {image_path}"
        )

        print(
            f"Reason: {e}"
        )

        return None


# ============================================================
# HASH DATASET
# ============================================================

def hash_dataset(folder, dataset_name):

    images = get_images(folder)

    print()
    print("=" * 70)
    print(f"HASHING {dataset_name.upper()} DATASET")
    print("=" * 70)

    print(
        f"Images found: {len(images)}"
    )

    hashes = {}

    for index, image_path in enumerate(
        images,
        start=1
    ):

        image_hash = calculate_hash(
            image_path
        )

        if image_hash is not None:

            hashes[image_path] = image_hash

        if (
            index % 100 == 0
            or index == len(images)
        ):

            print(
                f"Processed {index}/{len(images)}"
            )

    print(
        f"Successfully hashed: {len(hashes)}"
    )

    return hashes


# ============================================================
# COMPARE TWO DATASETS
# ============================================================

def compare_datasets(
    source_hashes,
    target_hashes,
    source_name,
    target_name
):

    print()
    print("=" * 70)
    print(
        f"CHECKING {source_name.upper()} ↔ "
        f"{target_name.upper()}"
    )
    print("=" * 70)

    matches = []

    total_target = len(target_hashes)

    for index, (
        target_path,
        target_hash
    ) in enumerate(
        target_hashes.items(),
        start=1
    ):

        best_match = None
        best_distance = None

        for (
            source_path,
            source_hash
        ) in source_hashes.items():

            distance = (
                target_hash - source_hash
            )

            if (
                best_distance is None
                or distance < best_distance
            ):

                best_distance = distance
                best_match = source_path

        if (
            best_match is not None
            and best_distance is not None
            and best_distance <= HASH_DISTANCE_THRESHOLD
        ):

            matches.append(
                (
                    target_path,
                    best_match,
                    best_distance
                )
            )

        if (
            index % 25 == 0
            or index == total_target
        ):

            print(
                f"Compared "
                f"{index}/{total_target} "
                f"target images"
            )

    # Sort by smallest pHash distance
    matches.sort(
        key=lambda x: x[2]
    )

    print()
    print(
        f"Potential matches: {len(matches)}"
    )

    return matches


# ============================================================
# WRITE MATCHES
# ============================================================

def write_matches(
    file,
    title,
    matches
):

    file.write("\n")
    file.write("=" * 70 + "\n")
    file.write(title + "\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        f"Potential matches: {len(matches)}\n\n"
    )

    if not matches:

        file.write(
            "NO POTENTIAL NEAR-DUPLICATES FOUND.\n"
        )

        return

    for number, (
        target_path,
        source_path,
        distance
    ) in enumerate(
        matches,
        start=1
    ):

        file.write(
            f"[{number}]\n"
        )

        file.write(
            f"Target image:\n"
            f"  {target_path}\n"
        )

        file.write(
            f"Closest source image:\n"
            f"  {source_path}\n"
        )

        file.write(
            f"pHash distance: {distance}\n"
        )

        if distance == 0:

            assessment = (
                "VERY HIGH - likely duplicate"
            )

        elif distance <= 3:

            assessment = (
                "VERY HIGH - highly similar"
            )

        else:

            assessment = (
                "HIGH / suspicious - manual review required"
            )

        file.write(
            f"Assessment: {assessment}\n"
        )

        file.write("\n")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "LEAKAGE-FREE DATASET "
        "NEAR-DUPLICATE CHECK"
    )
    print("=" * 70)

    print()
    print(
        f"Dataset: {BASE_DIR}"
    )

    print(
        f"Near-duplicate threshold: "
        f"{HASH_DISTANCE_THRESHOLD}"
    )

    # --------------------------------------------------------
    # Check directories
    # --------------------------------------------------------

    for directory in [
        TRAIN_DIR,
        VALIDATION_DIR,
        TEST_DIR
    ]:

        if not directory.exists():

            print()
            print(
                f"ERROR: Folder does not exist:"
                f"\n{directory}"
            )

            return

    # --------------------------------------------------------
    # Hash datasets
    # --------------------------------------------------------

    train_hashes = hash_dataset(
        TRAIN_DIR,
        "Train"
    )

    validation_hashes = hash_dataset(
        VALIDATION_DIR,
        "Validation"
    )

    test_hashes = hash_dataset(
        TEST_DIR,
        "Test"
    )

    # --------------------------------------------------------
    # Compare datasets
    # --------------------------------------------------------

    train_validation = compare_datasets(
        train_hashes,
        validation_hashes,
        "Train",
        "Validation"
    )

    train_test = compare_datasets(
        train_hashes,
        test_hashes,
        "Train",
        "Test"
    )

    validation_test = compare_datasets(
        validation_hashes,
        test_hashes,
        "Validation",
        "Test"
    )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("=" * 70 + "\n")

        file.write(
            "LEAKAGE-FREE DATASET "
            "NEAR-DUPLICATE REPORT\n"
        )

        file.write("=" * 70 + "\n\n")

        file.write(
            f"Train images       : "
            f"{len(train_hashes)}\n"
        )

        file.write(
            f"Validation images  : "
            f"{len(validation_hashes)}\n"
        )

        file.write(
            f"Test images        : "
            f"{len(test_hashes)}\n"
        )

        file.write(
            f"Hash threshold     : "
            f"{HASH_DISTANCE_THRESHOLD}\n"
        )

        write_matches(
            file,
            "TRAIN ↔ VALIDATION",
            train_validation
        )

        write_matches(
            file,
            "TRAIN ↔ TEST",
            train_test
        )

        write_matches(
            file,
            "VALIDATION ↔ TEST",
            validation_test
        )

        total_matches = (
            len(train_validation)
            + len(train_test)
            + len(validation_test)
        )

        file.write("\n")
        file.write("=" * 70 + "\n")
        file.write("SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        file.write(
            f"Train ↔ Validation : "
            f"{len(train_validation)}\n"
        )

        file.write(
            f"Train ↔ Test       : "
            f"{len(train_test)}\n"
        )

        file.write(
            f"Validation ↔ Test  : "
            f"{len(validation_test)}\n"
        )

        file.write(
            f"Total potential matches: "
            f"{total_matches}\n"
        )

        file.write("\n")
        file.write(
            "IMPORTANT:\n"
        )

        file.write(
            "Potential near-duplicates are NOT "
            "automatically removed.\n"
        )

        file.write(
            "They must be manually reviewed before "
            "final model training.\n"
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("NEAR-DUPLICATE CHECK COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Train ↔ Validation : "
        f"{len(train_validation)}"
    )

    print(
        f"Train ↔ Test       : "
        f"{len(train_test)}"
    )

    print(
        f"Validation ↔ Test  : "
        f"{len(validation_test)}"
    )

    total_matches = (
        len(train_validation)
        + len(train_test)
        + len(validation_test)
    )

    print()
    print(
        f"Total potential matches: "
        f"{total_matches}"
    )

    print()
    print(
        "Results saved to:"
    )

    print(
        OUTPUT_FILE
    )

    print()

    if total_matches == 0:

        print(
            "RESULT: No potential near-duplicates found."
        )

    else:

        print(
            "RESULT: Potential near-duplicates detected."
        )

        print(
            "Review the report before retraining."
        )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()