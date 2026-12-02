#training/check_internal_leakage.py
import os
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fftpack import dct


# ==============================================================
# CONFIGURATION
# ==============================================================

TRAIN_DIR = Path("dataset/train")
VAL_DIR = Path("dataset/validation")
TEST_DIR = Path("dataset/test")

PHASH_SIZE = 32
PHASH_LOW_SIZE = 8
NEAR_DUPLICATE_THRESHOLD = 6

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}


# ==============================================================
# GET ALL IMAGES
# ==============================================================

def get_images(folder):
    """
    Recursively collect all image files from a directory.
    """

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found:\n{folder.resolve()}"
        )

    images = []

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return sorted(images)


# ==============================================================
# EXACT SHA256 HASH
# ==============================================================

def calculate_sha256(filepath):
    """
    Calculate exact file hash.
    """

    sha256 = hashlib.sha256()

    with open(filepath, "rb") as f:
        while True:
            data = f.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# ==============================================================
# PERCEPTUAL HASH
# ==============================================================

def calculate_phash(filepath):
    """
    Calculate a perceptual hash.

    Images that are visually very similar should have
    similar perceptual hashes.
    """

    try:
        image = Image.open(filepath).convert("L")

        image = image.resize(
            (PHASH_SIZE, PHASH_SIZE),
            Image.Resampling.LANCZOS
        )

        pixels = np.asarray(image, dtype=np.float32)

        # 2D DCT
        dct_rows = dct(pixels, axis=0, norm="ortho")
        dct_image = dct(dct_rows, axis=1, norm="ortho")

        # Keep low-frequency coefficients
        low_freq = dct_image[
            :PHASH_LOW_SIZE,
            :PHASH_LOW_SIZE
        ]

        # Exclude DC coefficient
        values = low_freq.flatten()[1:]

        median = np.median(values)

        hash_bits = values > median

        return hash_bits

    except Exception as e:
        print(f"WARNING: Could not calculate perceptual hash:")
        print(f"  {filepath}")
        print(f"  Reason: {e}")
        return None


# ==============================================================
# HAMMING DISTANCE
# ==============================================================

def hamming_distance(hash1, hash2):
    """
    Calculate Hamming distance between two perceptual hashes.
    """

    return int(np.sum(hash1 != hash2))


# ==============================================================
# BUILD HASH DATABASE
# ==============================================================

def build_hash_database(filepaths, dataset_name):
    """
    Create exact and perceptual hash databases.
    """

    # IMPORTANT:
    # These MUST be dictionaries/lists in the correct form.
    exact_hashes = {}
    perceptual_hashes = []

    print("=" * 70)
    print(f"HASHING {dataset_name.upper()} DATASET")
    print("=" * 70)

    print(f"Images found: {len(filepaths)}")

    for index, filepath in enumerate(filepaths, start=1):

        # ----------------------------------------------------------
        # Exact hash
        # ----------------------------------------------------------

        try:
            exact_hash = calculate_sha256(filepath)

            if exact_hash not in exact_hashes:
                exact_hashes[exact_hash] = []

            exact_hashes[exact_hash].append(filepath)

        except Exception as e:
            print(f"ERROR hashing: {filepath}")
            print(f"Reason: {e}")
            continue

        # ----------------------------------------------------------
        # Perceptual hash
        # ----------------------------------------------------------

        perceptual_hash = calculate_phash(filepath)

        if perceptual_hash is not None:

            # IMPORTANT:
            # append() is used because this is a LIST.
            perceptual_hashes.append(
                (filepath, perceptual_hash)
            )

        # ----------------------------------------------------------
        # Progress
        # ----------------------------------------------------------

        if index % 100 == 0 or index == len(filepaths):
            print(
                f"Processed {index}/{len(filepaths)}"
            )

    print()

    return exact_hashes, perceptual_hashes


# ==============================================================
# CHECK EXACT DUPLICATES
# ==============================================================

def check_exact_duplicates(
    target_files,
    reference_exact_hashes
):
    """
    Find files in target dataset that are exact duplicates
    of files in reference dataset.
    """

    matches = []

    for filepath in target_files:

        try:
            file_hash = calculate_sha256(filepath)

            if file_hash in reference_exact_hashes:

                for original in reference_exact_hashes[file_hash]:

                    matches.append(
                        (
                            filepath,
                            original
                        )
                    )

        except Exception as e:

            print(
                f"ERROR checking exact duplicate: {filepath}"
            )

            print(f"Reason: {e}")

    return matches


# ==============================================================
# CHECK NEAR DUPLICATES
# ==============================================================

def check_near_duplicates(
    target_perceptual_hashes,
    reference_perceptual_hashes
):
    """
    Find visually similar images using perceptual hash.
    """

    matches = []

    total = len(target_perceptual_hashes)

    for index, (target_file, target_hash) in enumerate(
        target_perceptual_hashes,
        start=1
    ):

        for reference_file, reference_hash in reference_perceptual_hashes:

            distance = hamming_distance(
                target_hash,
                reference_hash
            )

            if distance <= NEAR_DUPLICATE_THRESHOLD:

                matches.append(
                    (
                        target_file,
                        reference_file,
                        distance
                    )
                )

        if index % 25 == 0 or index == total:

            print(
                f"Compared {index}/{total} target images"
            )

    return matches


# ==============================================================
# WRITE RESULTS
# ==============================================================

def write_results(
    output_file,
    train_val_exact,
    train_test_exact,
    val_test_exact,
    train_val_near,
    train_test_near,
    val_test_near
):

    with open(output_file, "w", encoding="utf-8") as f:

        f.write("=" * 70 + "\n")
        f.write("INTERNAL DATASET LEAKAGE CHECK RESULTS\n")
        f.write("=" * 70 + "\n\n")

        # ----------------------------------------------------------
        # Exact duplicates
        # ----------------------------------------------------------

        f.write("=" * 70 + "\n")
        f.write("EXACT DUPLICATES\n")
        f.write("=" * 70 + "\n\n")

        exact_groups = [
            (
                "TRAIN ↔ VALIDATION",
                train_val_exact
            ),
            (
                "TRAIN ↔ TEST",
                train_test_exact
            ),
            (
                "VALIDATION ↔ TEST",
                val_test_exact
            )
        ]

        total_exact = 0

        for title, matches in exact_groups:

            f.write(f"{title}\n")
            f.write("-" * 70 + "\n")

            f.write(
                f"Exact duplicate matches: {len(matches)}\n\n"
            )

            total_exact += len(matches)

            for target, reference in matches:

                f.write(
                    f"Dataset A:\n"
                    f"  {target}\n"
                )

                f.write(
                    f"Dataset B:\n"
                    f"  {reference}\n"
                )

                f.write("\n")

        # ----------------------------------------------------------
        # Near duplicates
        # ----------------------------------------------------------

        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("POTENTIAL NEAR-DUPLICATES\n")
        f.write("=" * 70 + "\n\n")

        near_groups = [
            (
                "TRAIN ↔ VALIDATION",
                train_val_near
            ),
            (
                "TRAIN ↔ TEST",
                train_test_near
            ),
            (
                "VALIDATION ↔ TEST",
                val_test_near
            )
        ]

        total_near = 0

        for title, matches in near_groups:

            f.write(f"{title}\n")
            f.write("-" * 70 + "\n")

            f.write(
                f"Potential near-duplicates: {len(matches)}\n\n"
            )

            total_near += len(matches)

            for target, reference, distance in matches:

                f.write(
                    f"Dataset A:\n"
                    f"  {target}\n"
                )

                f.write(
                    f"Dataset B:\n"
                    f"  {reference}\n"
                )

                f.write(
                    f"Perceptual hash distance: {distance}\n"
                )

                f.write("\n")

        # ----------------------------------------------------------
        # Summary
        # ----------------------------------------------------------

        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        f.write(
            f"Total exact duplicate matches : {total_exact}\n"
        )

        f.write(
            f"Total potential near-duplicates : {total_near}\n"
        )

        f.write("\n")

        if total_exact == 0 and total_near == 0:

            f.write(
                "RESULT: NO IMAGE LEAKAGE DETECTED.\n"
            )

        elif total_exact == 0:

            f.write(
                "RESULT: No exact duplicates detected.\n"
            )

            f.write(
                "Potential near-duplicates require manual review.\n"
            )

        else:

            f.write(
                "RESULT: EXACT DUPLICATES DETECTED.\n"
            )

            f.write(
                "Dataset leakage must be resolved before final evaluation.\n"
            )


# ==============================================================
# MAIN
# ==============================================================

def main():

    print()
    print("=" * 70)
    print("INTERNAL DATASET LEAKAGE CHECK")
    print("=" * 70)

    print()
    print("Checking:")
    print("TRAIN ↔ VALIDATION")
    print("TRAIN ↔ TEST")
    print("VALIDATION ↔ TEST")

    print()
    print(f"Train      : {TRAIN_DIR}")
    print(f"Validation : {VAL_DIR}")
    print(f"Test       : {TEST_DIR}")
    print()

    # ----------------------------------------------------------
    # Load images
    # ----------------------------------------------------------

    train_files = get_images(TRAIN_DIR)
    val_files = get_images(VAL_DIR)
    test_files = get_images(TEST_DIR)

    print("=" * 70)
    print("IMAGE COUNTS")
    print("=" * 70)

    print(f"Train       : {len(train_files)} images")
    print(f"Validation  : {len(val_files)} images")
    print(f"Test        : {len(test_files)} images")
    print()

    # ----------------------------------------------------------
    # Build hash databases
    # ----------------------------------------------------------

    train_exact, train_perceptual = build_hash_database(
        train_files,
        "train"
    )

    val_exact, val_perceptual = build_hash_database(
        val_files,
        "validation"
    )

    test_exact, test_perceptual = build_hash_database(
        test_files,
        "test"
    )

    # ----------------------------------------------------------
    # Exact duplicate checks
    # ----------------------------------------------------------

    print("=" * 70)
    print("CHECKING EXACT DUPLICATES")
    print("=" * 70)

    print()
    print("TRAIN ↔ VALIDATION")

    train_val_exact = check_exact_duplicates(
        val_files,
        train_exact
    )

    print(
        f"Exact matches: {len(train_val_exact)}"
    )

    print()
    print("TRAIN ↔ TEST")

    train_test_exact = check_exact_duplicates(
        test_files,
        train_exact
    )

    print(
        f"Exact matches: {len(train_test_exact)}"
    )

    print()
    print("VALIDATION ↔ TEST")

    val_test_exact = check_exact_duplicates(
        test_files,
        val_exact
    )

    print(
        f"Exact matches: {len(val_test_exact)}"
    )

    # ----------------------------------------------------------
    # Near duplicate checks
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("CHECKING POTENTIAL NEAR-DUPLICATES")
    print("=" * 70)

    print()
    print(
        f"Near-duplicate threshold: "
        f"{NEAR_DUPLICATE_THRESHOLD}"
    )

    print()
    print("TRAIN ↔ VALIDATION")

    train_val_near = check_near_duplicates(
        val_perceptual,
        train_perceptual
    )

    print(
        f"Potential matches: {len(train_val_near)}"
    )

    print()
    print("TRAIN ↔ TEST")

    train_test_near = check_near_duplicates(
        test_perceptual,
        train_perceptual
    )

    print(
        f"Potential matches: {len(train_test_near)}"
    )

    print()
    print("VALIDATION ↔ TEST")

    val_test_near = check_near_duplicates(
        test_perceptual,
        val_perceptual
    )

    print(
        f"Potential matches: {len(val_test_near)}"
    )

    # ----------------------------------------------------------
    # Save results
    # ----------------------------------------------------------

    output_dir = Path("results")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        "internal_dataset_leakage_results.txt"
    )

    write_results(
        output_file,
        train_val_exact,
        train_test_exact,
        val_test_exact,
        train_val_near,
        train_test_near,
        val_test_near
    )

    # ----------------------------------------------------------
    # Final summary
    # ----------------------------------------------------------

    total_exact = (
        len(train_val_exact)
        + len(train_test_exact)
        + len(val_test_exact)
    )

    total_near = (
        len(train_val_near)
        + len(train_test_near)
        + len(val_test_near)
    )

    print()
    print("=" * 70)
    print("INTERNAL DATASET LEAKAGE CHECK COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Exact duplicate matches      : {total_exact}"
    )

    print(
        f"Potential near-duplicates     : {total_near}"
    )

    print()
    print("Results saved to:")
    print(output_file)

    print()

    if total_exact == 0 and total_near == 0:

        print(
            "RESULT: NO DATASET LEAKAGE DETECTED."
        )

    elif total_exact == 0:

        print(
            "RESULT: No exact duplicates detected."
        )

        print(
            "Review potential near-duplicates manually."
        )

    else:

        print(
            "WARNING: Exact duplicates were detected."
        )

        print(
            "Do NOT claim the internal evaluation is leakage-free "
            "until they are removed."
        )

    print()


# ==============================================================
# RUN
# ==============================================================

if __name__ == "__main__":
    main()