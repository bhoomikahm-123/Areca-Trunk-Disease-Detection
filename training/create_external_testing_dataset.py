
import shutil
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path(
    "dataset/final_testing_clean/final_testing"
)

OUTPUT_DIR = Path(
    "dataset/final_testing_external"
)

NEAR_DUPLICATE_FILE = Path(
    "dataset/final_testing_clean/near_duplicate_matches.txt"
)


# ============================================================
# CLASS NAME MAPPING
# ============================================================

CLASS_MAPPING = {
    "Healthy_Trunk": "Healthy",
    "Stem_bleeding": "Stem_Bleeding",
    "stem cracking": "Stem_Cracking",
}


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
    ".webp",
}


# ============================================================
# READ EXCLUDED FILES
# ============================================================

def read_excluded_files():

    excluded = set()

    if not NEAR_DUPLICATE_FILE.exists():
        print("ERROR: Near-duplicate report not found:")
        print(NEAR_DUPLICATE_FILE)
        return excluded

    with open(
        NEAR_DUPLICATE_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        lines = f.readlines()

    for line in lines:

        line = line.strip()

        if line.startswith(
            "dataset\\final_testing_clean\\final_testing\\"
        ):

            # Convert Windows path to Path-compatible form
            path = Path(line)

            excluded.add(
                str(path).lower()
            )

    return excluded


# ============================================================
# GET IMAGES
# ============================================================

def get_images(folder):

    images = []

    for path in folder.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            images.append(path)

    return sorted(images)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATE FINAL EXTERNAL-TESTING DATASET")
    print("=" * 70)

    print()
    print(f"Source dataset : {SOURCE_DIR}")
    print(f"Output dataset : {OUTPUT_DIR}")
    print()

    # --------------------------------------------------------
    # Check source
    # --------------------------------------------------------

    if not SOURCE_DIR.exists():

        print("ERROR: Source dataset does not exist.")
        return

    # --------------------------------------------------------
    # Read near-duplicate exclusions
    # --------------------------------------------------------

    print("=" * 70)
    print("LOADING NEAR-DUPLICATE EXCLUSIONS")
    print("=" * 70)

    excluded_files = read_excluded_files()

    print()
    print(
        f"Potential near-duplicate files to exclude: "
        f"{len(excluded_files)}"
    )

    # --------------------------------------------------------
    # Remove old output if it exists
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():

        print()
        print("Removing previous external-testing dataset...")

        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    copied_counts = {
        "Healthy": 0,
        "Stem_Bleeding": 0,
        "Stem_Cracking": 0,
    }

    excluded_count = 0
    unlabelled_count = 0

    # --------------------------------------------------------
    # Process each class
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CREATING EXTERNAL-TESTING DATASET")
    print("=" * 70)

    for source_class, target_class in CLASS_MAPPING.items():

        source_class_dir = SOURCE_DIR / source_class
        target_class_dir = OUTPUT_DIR / target_class

        target_class_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if not source_class_dir.exists():

            print()
            print(
                f"WARNING: Missing class folder: "
                f"{source_class_dir}"
            )

            continue

        images = get_images(source_class_dir)

        print()
        print(
            f"Processing {source_class}: "
            f"{len(images)} images"
        )

        for image_path in images:

            normalized_path = str(
                image_path
            ).lower()

            # ------------------------------------------------
            # Exclude near-duplicate
            # ------------------------------------------------

            if normalized_path in excluded_files:

                excluded_count += 1

                print(
                    f"EXCLUDED: {image_path.name}"
                )

                continue

            # ------------------------------------------------
            # Copy to normalized class directory
            # ------------------------------------------------

            destination = (
                target_class_dir
                / image_path.name
            )

            shutil.copy2(
                image_path,
                destination
            )

            copied_counts[target_class] += 1

    # --------------------------------------------------------
    # Count unlabelled images
    # --------------------------------------------------------

    all_source_images = get_images(SOURCE_DIR)

    labelled_source_images = []

    for source_class in CLASS_MAPPING:

        class_dir = SOURCE_DIR / source_class

        if class_dir.exists():

            labelled_source_images.extend(
                get_images(class_dir)
            )

    unlabelled_count = (
        len(all_source_images)
        - len(labelled_source_images)
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    total_copied = sum(
        copied_counts.values()
    )

    print()
    print("=" * 70)
    print("EXTERNAL-TESTING DATASET CREATED")
    print("=" * 70)

    print()
    print(
        f"Original clean images       : "
        f"{len(all_source_images)}"
    )

    print(
        f"Near-duplicates excluded    : "
        f"{excluded_count}"
    )

    print(
        f"Unlabelled images ignored   : "
        f"{unlabelled_count}"
    )

    print(
        f"Final labelled images       : "
        f"{total_copied}"
    )

    print()
    print("Class distribution:")
    print(
        f"Healthy       : "
        f"{copied_counts['Healthy']}"
    )
    print(
        f"Stem_Bleeding : "
        f"{copied_counts['Stem_Bleeding']}"
    )
    print(
        f"Stem_Cracking : "
        f"{copied_counts['Stem_Cracking']}"
    )

    print()
    print("Output:")
    print(OUTPUT_DIR)

    print()
    print("=" * 70)

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    expected = (
        len(all_source_images)
        - excluded_count
        - unlabelled_count
    )

    if total_copied == expected:

        print(
            "VALIDATION PASSED: "
            "Image counts are consistent."
        )

    else:

        print(
            "WARNING: Image count mismatch."
        )

        print(
            f"Expected: {expected}"
        )

        print(
            f"Actual: {total_copied}"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()


