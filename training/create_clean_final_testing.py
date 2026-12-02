
import os
import shutil
import hashlib
from collections import defaultdict


# ============================================================
# PATHS
# ============================================================

RAW_DIR = os.path.join(
    "dataset",
    "raw"
)

FINAL_DIR = os.path.join(
    "dataset",
    "final_testing"
)

CLEAN_DIR = os.path.join(
    "dataset",
    "final_testing_clean"
)


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# SHA-256 FUNCTION
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            data = file.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# ============================================================
# GET IMAGES
# ============================================================

def get_images(folder):

    images = []

    for root, _, files in os.walk(folder):

        for filename in files:

            extension = os.path.splitext(
                filename
            )[1].lower()

            if extension in IMAGE_EXTENSIONS:

                images.append(
                    os.path.join(root, filename)
                )

    return images


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CREATING CLEAN FINAL-TESTING DATASET")
print("=" * 70)

print(f"\nOriginal dataset : {RAW_DIR}")
print(f"Final testing    : {FINAL_DIR}")
print(f"Clean output     : {CLEAN_DIR}")


# ============================================================
# CHECK DIRECTORIES
# ============================================================

if not os.path.exists(RAW_DIR):

    raise FileNotFoundError(
        f"Raw dataset not found: {RAW_DIR}"
    )

if not os.path.exists(FINAL_DIR):

    raise FileNotFoundError(
        f"Final testing dataset not found: {FINAL_DIR}"
    )


# ============================================================
# REMOVE OLD CLEAN DATASET IF IT EXISTS
# ============================================================

if os.path.exists(CLEAN_DIR):

    print(
        "\nExisting clean dataset found."
    )

    print(
        "Removing old clean dataset..."
    )

    shutil.rmtree(CLEAN_DIR)


os.makedirs(
    CLEAN_DIR,
    exist_ok=True
)


# ============================================================
# HASH ORIGINAL DATASET
# ============================================================

print("\n" + "=" * 70)
print("HASHING ORIGINAL DATASET")
print("=" * 70)

raw_images = get_images(RAW_DIR)

raw_hashes = defaultdict(list)

for index, image_path in enumerate(
    raw_images,
    start=1
):

    image_hash = calculate_sha256(
        image_path
    )

    raw_hashes[image_hash].append(
        image_path
    )

    if index % 200 == 0:

        print(
            f"Processed original images: {index}"
        )


print(
    f"\nOriginal images hashed: {len(raw_images)}"
)


# ============================================================
# PROCESS FINAL-TESTING DATASET
# ============================================================

print("\n" + "=" * 70)
print("PROCESSING FINAL-TESTING DATASET")
print("=" * 70)

final_images = get_images(FINAL_DIR)

print(
    f"\nFinal-testing images found: {len(final_images)}"
)


copied_count = 0
excluded_count = 0

excluded_images = []


for index, image_path in enumerate(
    final_images,
    start=1
):

    image_hash = calculate_sha256(
        image_path
    )

    # --------------------------------------------------------
    # CHECK EXACT DUPLICATE
    # --------------------------------------------------------

    if image_hash in raw_hashes:

        excluded_count += 1

        excluded_images.append(
            image_path
        )

        continue


    # --------------------------------------------------------
    # DETERMINE RELATIVE PATH
    # --------------------------------------------------------

    relative_path = os.path.relpath(
        image_path,
        FINAL_DIR
    )

    destination_path = os.path.join(
        CLEAN_DIR,
        relative_path
    )


    # --------------------------------------------------------
    # CREATE DESTINATION FOLDER
    # --------------------------------------------------------

    destination_folder = os.path.dirname(
        destination_path
    )

    os.makedirs(
        destination_folder,
        exist_ok=True
    )


    # --------------------------------------------------------
    # COPY IMAGE
    # --------------------------------------------------------

    shutil.copy2(
        image_path,
        destination_path
    )

    copied_count += 1


    if index % 50 == 0:

        print(
            f"Processed final-testing images: {index}"
        )


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("CLEAN DATASET CREATION COMPLETE")
print("=" * 70)

print(
    f"\nOriginal final-testing images : "
    f"{len(final_images)}"
)

print(
    f"Exact duplicates excluded     : "
    f"{excluded_count}"
)

print(
    f"Clean images copied           : "
    f"{copied_count}"
)


# ============================================================
# CLASS COUNTS
# ============================================================

print("\n" + "=" * 70)
print("CLEAN DATASET CLASS DISTRIBUTION")
print("=" * 70)


class_folders = [
    "Healthy_Trunk",
    "Stem_bleeding",
    "stem cracking"
]


total_class_images = 0


for class_name in class_folders:

    class_path = os.path.join(
        CLEAN_DIR,
        "final_testing",
        class_name
    )

    if not os.path.exists(class_path):

        print(
            f"{class_name}: folder not found"
        )

        continue


    class_images = get_images(
        class_path
    )

    count = len(class_images)

    total_class_images += count

    print(
        f"{class_name:20s}: {count}"
    )


print(
    f"\nTotal labelled clean images: "
    f"{total_class_images}"
)


# ============================================================
# SAVE EXCLUDED FILE LIST
# ============================================================

excluded_list_path = os.path.join(
    CLEAN_DIR,
    "excluded_exact_duplicates.txt"
)

with open(
    excluded_list_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "EXACT DUPLICATES EXCLUDED FROM FINAL TESTING\n"
    )

    file.write("=" * 60 + "\n\n")

    for image_path in excluded_images:

        file.write(
            image_path + "\n"
        )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\nExcluded duplicate list saved to:")

print(
    excluded_list_path
)

print("\nOriginal final-testing dataset was NOT modified.")

print("\n" + "=" * 70)
print("READY FOR NEAR-DUPLICATE CHECK")
print("=" * 70)

