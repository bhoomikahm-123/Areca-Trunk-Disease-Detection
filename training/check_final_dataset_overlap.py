
import os
import hashlib
from collections import defaultdict

# ============================================================
# PATHS
# ============================================================

RAW_DIR = os.path.join("dataset", "raw")

# Change this if your final-testing folder has a different name
FINAL_DIR = os.path.join("dataset", "final_testing")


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
# COLLECT IMAGE FILES
# ============================================================

def get_images(folder):

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    images = []

    if not os.path.exists(folder):
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    for root, _, files in os.walk(folder):

        for filename in files:

            extension = os.path.splitext(
                filename
            )[1].lower()

            if extension in extensions:

                images.append(
                    os.path.join(root, filename)
                )

    return images


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FINAL DATASET OVERLAP CHECK")
print("=" * 70)

print(f"\nOriginal dataset : {RAW_DIR}")
print(f"Final testing    : {FINAL_DIR}")


# ============================================================
# FIND IMAGES
# ============================================================

raw_images = get_images(RAW_DIR)
final_images = get_images(FINAL_DIR)

print("\nImage counts:")
print(f"Original dataset images : {len(raw_images)}")
print(f"Final testing images    : {len(final_images)}")


# ============================================================
# HASH ORIGINAL DATASET
# ============================================================

print("\n" + "=" * 70)
print("HASHING ORIGINAL DATASET")
print("=" * 70)

raw_hashes = defaultdict(list)

for index, image_path in enumerate(raw_images, start=1):

    image_hash = calculate_sha256(image_path)

    raw_hashes[image_hash].append(
        image_path
    )

    if index % 200 == 0:
        print(
            f"Processed original images: {index}"
        )


# ============================================================
# CHECK FINAL DATASET
# ============================================================

print("\n" + "=" * 70)
print("CHECKING FINAL TESTING IMAGES")
print("=" * 70)

exact_duplicates = []

for index, image_path in enumerate(
    final_images,
    start=1
):

    image_hash = calculate_sha256(
        image_path
    )

    if image_hash in raw_hashes:

        exact_duplicates.append(
            (
                image_path,
                raw_hashes[image_hash]
            )
        )

    if index % 50 == 0:
        print(
            f"Processed final-testing images: {index}"
        )


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("OVERLAP CHECK RESULTS")
print("=" * 70)

print(
    f"\nExact duplicate final-testing images: "
    f"{len(exact_duplicates)}"
)


if len(exact_duplicates) == 0:

    print(
        "\nSUCCESS: No exact duplicate files were found."
    )

    print(
        "The final-testing dataset is independent "
        "at the exact-file level."
    )

else:

    print(
        "\nWARNING: Exact duplicates were found."
    )

    print(
        "\nDuplicate details:"
    )

    for final_image, original_images in exact_duplicates:

        print(
            f"\nFinal testing image:"
        )
        print(
            f"  {final_image}"
        )

        print(
            "Matches original:"
        )

        for original_image in original_images:

            print(
                f"  {original_image}"
            )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("NEXT QUALITY-CONTROL STEP")
print("=" * 70)

if len(exact_duplicates) == 0:

    print(
        "Next: perform a visual near-duplicate check."
    )

    print(
        "After that, we can run external final testing."
    )

else:

    print(
        "Remove or exclude exact duplicates before "
        "performing the final external evaluation."
    )

print("=" * 70)

