#training/create_leakage_free_dataset.py
import shutil
from pathlib import Path
from collections import defaultdict


# ==============================================================
# CONFIGURATION
# ==============================================================

TRAIN_DIR = Path("dataset/train")
VAL_DIR = Path("dataset/validation")
TEST_DIR = Path("dataset/test")

OUTPUT_DIR = Path("dataset/leakage_free")

RESULT_FILE = Path(
    "results/internal_dataset_leakage_results.txt"
)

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

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found:\n{folder.resolve()}"
        )

    images = []

    for path in folder.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            images.append(path)

    return sorted(images)


# ==============================================================
# LOAD EXACT DUPLICATES FROM REPORT
# ==============================================================

def load_exact_duplicates():

    if not RESULT_FILE.exists():

        raise FileNotFoundError(
            f"Leakage result file not found:\n"
            f"{RESULT_FILE.resolve()}"
        )

    text = RESULT_FILE.read_text(
        encoding="utf-8"
    )

    duplicate_pairs = []

    lines = text.splitlines()

    current_a = None
    current_b = None

    for i, line in enumerate(lines):

        stripped = line.strip()

        if stripped == "Dataset A:":

            if i + 1 < len(lines):

                current_a = lines[i + 1].strip()

        elif stripped == "Dataset B:":

            if i + 1 < len(lines):

                current_b = lines[i + 1].strip()

                if current_a and current_b:

                    duplicate_pairs.append(
                        (
                            Path(current_a),
                            Path(current_b)
                        )
                    )

                    current_a = None
                    current_b = None

    return duplicate_pairs


# ==============================================================
# NORMALIZE PATH
# ==============================================================

def normalize_path(path):

    return Path(
        str(path)
        .replace("/", "\\")
    ).resolve()


# ==============================================================
# DETERMINE FILE TO REMOVE
# ==============================================================

def choose_file_to_remove(path_a, path_b):

    a = normalize_path(path_a)
    b = normalize_path(path_b)

    train_root = normalize_path(TRAIN_DIR)
    val_root = normalize_path(VAL_DIR)
    test_root = normalize_path(TEST_DIR)

    a_is_train = train_root in a.parents
    b_is_train = train_root in b.parents

    a_is_val = val_root in a.parents
    b_is_val = val_root in b.parents

    a_is_test = test_root in a.parents
    b_is_test = test_root in b.parents

    # ----------------------------------------------------------
    # Priority:
    #
    # Keep TRAIN whenever possible.
    # Remove from VALIDATION/TEST.
    # If validation and test overlap, remove from TEST.
    # ----------------------------------------------------------

    if a_is_train and b_is_val:
        return b

    if b_is_train and a_is_val:
        return a

    if a_is_train and b_is_test:
        return b

    if b_is_train and a_is_test:
        return a

    if a_is_val and b_is_test:
        return b

    if b_is_val and a_is_test:
        return a

    # ----------------------------------------------------------
    # Fallback
    # ----------------------------------------------------------

    # If the pair cannot be classified,
    # remove the second file.
    return b


# ==============================================================
# BUILD EXCLUSION SET
# ==============================================================

def build_exclusion_set(duplicate_pairs):

    excluded = set()

    print()
    print("=" * 70)
    print("EXACT DUPLICATE EXCLUSION PLAN")
    print("=" * 70)

    print()

    for path_a, path_b in duplicate_pairs:

        remove_path = choose_file_to_remove(
            path_a,
            path_b
        )

        remove_path = normalize_path(remove_path)

        excluded.add(remove_path)

        print("DUPLICATE PAIR")
        print(f"  A: {path_a}")
        print(f"  B: {path_b}")
        print(f"  REMOVE: {remove_path}")
        print()

    return excluded


# ==============================================================
# COPY DATASET
# ==============================================================

def copy_dataset(source_dir, destination_dir, excluded):

    all_images = get_images(source_dir)

    copied = 0
    excluded_count = 0

    for source_file in all_images:

        normalized_source = normalize_path(
            source_file
        )

        # ------------------------------------------------------
        # Exclude confirmed duplicate
        # ------------------------------------------------------

        if normalized_source in excluded:

            excluded_count += 1

            print(
                f"EXCLUDED: {source_file}"
            )

            continue

        # ------------------------------------------------------
        # Preserve relative structure
        # ------------------------------------------------------

        relative_path = source_file.relative_to(
            source_dir
        )

        destination_file = (
            destination_dir / relative_path
        )

        destination_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(
            source_file,
            destination_file
        )

        copied += 1

    return len(all_images), copied, excluded_count


# ==============================================================
# WRITE REPORT
# ==============================================================

def write_report(
    duplicate_pairs,
    excluded,
    counts
):

    output_report = (
        OUTPUT_DIR /
        "leakage_free_dataset_report.txt"
    )

    with open(
        output_report,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "=" * 70 + "\n"
        )

        f.write(
            "LEAKAGE-FREE DATASET CREATION REPORT\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        f.write(
            "Original dataset was NOT modified.\n\n"
        )

        f.write(
            f"Exact duplicate pairs detected: "
            f"{len(duplicate_pairs)}\n"
        )

        f.write(
            f"Files excluded: {len(excluded)}\n\n"
        )

        f.write(
            "=" * 70 + "\n"
        )

        f.write(
            "DATASET COUNTS\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        for name, values in counts.items():

            original, copied, excluded_count = values

            f.write(
                f"{name}\n"
            )

            f.write(
                f"  Original : {original}\n"
            )

            f.write(
                f"  Copied   : {copied}\n"
            )

            f.write(
                f"  Excluded : {excluded_count}\n\n"
            )

        f.write(
            "=" * 70 + "\n"
        )

        f.write(
            "EXCLUDED FILES\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        for filepath in sorted(excluded):

            f.write(
                f"{filepath}\n"
            )

        f.write("\n")

        f.write(
            "IMPORTANT:\n"
        )

        f.write(
            "Potential near-duplicates were NOT automatically removed.\n"
        )

        f.write(
            "They require manual review before final dataset approval.\n"
        )

    return output_report


# ==============================================================
# VALIDATE OUTPUT
# ==============================================================

def validate_output():

    print()
    print("=" * 70)
    print("VALIDATING LEAKAGE-FREE DATASET")
    print("=" * 70)

    total = 0

    for split in [
        "train",
        "validation",
        "test"
    ]:

        split_dir = OUTPUT_DIR / split

        images = get_images(split_dir)

        print(
            f"{split.capitalize():12s}: "
            f"{len(images)} images"
        )

        total += len(images)

    print()
    print(
        f"Total leakage-free images: {total}"
    )

    return total


# ==============================================================
# MAIN
# ==============================================================

def main():

    print()
    print("=" * 70)
    print("CREATING LEAKAGE-FREE INTERNAL DATASET")
    print("=" * 70)

    print()
    print("Original dataset:")
    print("  dataset\\train")
    print("  dataset\\validation")
    print("  dataset\\test")

    print()
    print("Output dataset:")
    print(f"  {OUTPUT_DIR}")

    print()
    print(
        "IMPORTANT: Original dataset will NOT be modified."
    )

    # ----------------------------------------------------------
    # Load duplicate information
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("LOADING EXACT DUPLICATE RESULTS")
    print("=" * 70)

    duplicate_pairs = load_exact_duplicates()

    print()
    print(
        f"Exact duplicate pairs loaded: "
        f"{len(duplicate_pairs)}"
    )

    if len(duplicate_pairs) == 0:

        print()
        print(
            "No exact duplicates found in the report."
        )

        return

    # ----------------------------------------------------------
    # Build exclusion set
    # ----------------------------------------------------------

    excluded = build_exclusion_set(
        duplicate_pairs
    )

    print()
    print(
        f"Unique files selected for exclusion: "
        f"{len(excluded)}"
    )

    # ----------------------------------------------------------
    # Create output directory
    # ----------------------------------------------------------

    if OUTPUT_DIR.exists():

        print()
        print(
            "WARNING: Output directory already exists:"
        )

        print(
            OUTPUT_DIR
        )

        print()

        response = input(
            "Delete and recreate it? (yes/no): "
        )

        if response.lower() != "yes":

            print(
                "Operation cancelled."
            )

            return

        shutil.rmtree(
            OUTPUT_DIR
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------------------
    # Copy train
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("COPYING TRAIN DATASET")
    print("=" * 70)

    train_dest = OUTPUT_DIR / "train"

    train_counts = copy_dataset(
        TRAIN_DIR,
        train_dest,
        excluded
    )

    print()
    print(
        f"Train original : {train_counts[0]}"
    )

    print(
        f"Train copied   : {train_counts[1]}"
    )

    print(
        f"Train excluded : {train_counts[2]}"
    )

    # ----------------------------------------------------------
    # Copy validation
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("COPYING VALIDATION DATASET")
    print("=" * 70)

    val_dest = OUTPUT_DIR / "validation"

    val_counts = copy_dataset(
        VAL_DIR,
        val_dest,
        excluded
    )

    print()
    print(
        f"Validation original : {val_counts[0]}"
    )

    print(
        f"Validation copied   : {val_counts[1]}"
    )

    print(
        f"Validation excluded : {val_counts[2]}"
    )

    # ----------------------------------------------------------
    # Copy test
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("COPYING TEST DATASET")
    print("=" * 70)

    test_dest = OUTPUT_DIR / "test"

    test_counts = copy_dataset(
        TEST_DIR,
        test_dest,
        excluded
    )

    print()
    print(
        f"Test original : {test_counts[0]}"
    )

    print(
        f"Test copied   : {test_counts[1]}"
    )

    print(
        f"Test excluded : {test_counts[2]}"
    )

    # ----------------------------------------------------------
    # Reports
    # ----------------------------------------------------------

    counts = {
        "TRAIN": train_counts,
        "VALIDATION": val_counts,
        "TEST": test_counts
    }

    report = write_report(
        duplicate_pairs,
        excluded,
        counts
    )

    # ----------------------------------------------------------
    # Validate
    # ----------------------------------------------------------

    total = validate_output()

    # ----------------------------------------------------------
    # Final summary
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("LEAKAGE-FREE DATASET CREATION COMPLETE")
    print("=" * 70)

    print()

    print(
        f"Exact duplicate pairs : "
        f"{len(duplicate_pairs)}"
    )

    print(
        f"Files excluded        : "
        f"{len(excluded)}"
    )

    print(
        f"Images remaining      : "
        f"{total}"
    )

    print()

    print(
        "Output dataset:"
    )

    print(
        "dataset\\leakage_free"
    )

    print()

    print(
        "Report:"
    )

    print(
        report
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "130 potential near-duplicates were NOT removed."
    )

    print(
        "They must be reviewed separately."
    )

    print()

    print(
        "NEXT STEP: Review the near-duplicate matches "
        "before retraining."
    )

    print()


if __name__ == "__main__":
    main()