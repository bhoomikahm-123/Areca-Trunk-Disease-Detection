import os
from PIL import Image

# ==============================================================
# ARECANUT AI - LEAKAGE-FREE DATASET VERIFICATION
# ==============================================================

BASE_DIR = "dataset/leakage_free"

SPLITS = {
    "Train": os.path.join(BASE_DIR, "train"),
    "Validation": os.path.join(BASE_DIR, "validation"),
    "Test": os.path.join(BASE_DIR, "test")
}

# Allow both naming styles
CLASS_NAMES = {
    "Healthy": ["Healthy", "Healthy_Trunk"],
    "Stem_Bleeding": ["Stem_Bleeding", "Stem_bleeding"],
    "Stem_Cracking": ["Stem_Cracking", "stem cracking"]
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def get_class_folder(split_path, possible_names):
    for name in possible_names:
        path = os.path.join(split_path, name)
        if os.path.isdir(path):
            return path
    return None


def verify_image(filepath):
    try:
        with Image.open(filepath) as img:
            img.verify()
        return True
    except Exception:
        return False


print("=" * 70)
print("ARECANUT AI - LEAKAGE-FREE DATASET VERIFICATION")
print("=" * 70)

grand_total = 0
grand_valid = 0
grand_invalid = 0

overall_counts = {
    "Healthy": 0,
    "Stem_Bleeding": 0,
    "Stem_Cracking": 0
}

split_counts = {}

for split_name, split_path in SPLITS.items():

    print()
    print("=" * 70)
    print(f"{split_name.upper()} DATASET")
    print("=" * 70)

    if not os.path.isdir(split_path):
        print(f"ERROR: Folder not found: {split_path}")
        continue

    split_counts[split_name] = {}

    split_total = 0
    split_valid = 0
    split_invalid = 0

    for class_name, possible_names in CLASS_NAMES.items():

        class_path = get_class_folder(split_path, possible_names)

        if class_path is None:
            print()
            print(f"{class_name}: FOLDER NOT FOUND")
            split_counts[split_name][class_name] = 0
            continue

        files = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ]

        valid = 0
        invalid = 0

        for filename in files:

            filepath = os.path.join(class_path, filename)

            if verify_image(filepath):
                valid += 1
            else:
                invalid += 1

        total = len(files)

        print()
        print(f"{class_name}")
        print("-" * 50)
        print(f"Total image files : {total}")
        print(f"Valid images      : {valid}")
        print(f"Invalid images    : {invalid}")

        split_counts[split_name][class_name] = total

        overall_counts[class_name] += total

        split_total += total
        split_valid += valid
        split_invalid += invalid

    print()
    print(f"{split_name} total       : {split_total}")
    print(f"{split_name} valid       : {split_valid}")
    print(f"{split_name} invalid     : {split_invalid}")

    grand_total += split_total
    grand_valid += split_valid
    grand_invalid += split_invalid


# ==============================================================
# SUMMARY
# ==============================================================

print()
print("=" * 70)
print("LEAKAGE-FREE DATASET SUMMARY")
print("=" * 70)

print()
print("Class distribution across all splits:")
print("-" * 50)

for class_name, count in overall_counts.items():
    print(f"{class_name:<20}: {count:>5}")

print("-" * 50)
print(f"{'Total images':<20}: {grand_total:>5}")
print(f"{'Valid images':<20}: {grand_valid:>5}")
print(f"{'Invalid images':<20}: {grand_invalid:>5}")


# ==============================================================
# SPLIT SUMMARY
# ==============================================================

print()
print("=" * 70)
print("TRAIN / VALIDATION / TEST DISTRIBUTION")
print("=" * 70)

print()
print(
    f"{'Split':<15}"
    f"{'Healthy':>12}"
    f"{'Bleeding':>12}"
    f"{'Cracking':>12}"
    f"{'Total':>10}"
)

print("-" * 61)

for split_name in SPLITS:

    counts = split_counts.get(split_name, {})

    healthy = counts.get("Healthy", 0)
    bleeding = counts.get("Stem_Bleeding", 0)
    cracking = counts.get("Stem_Cracking", 0)

    total = healthy + bleeding + cracking

    print(
        f"{split_name:<15}"
        f"{healthy:>12}"
        f"{bleeding:>12}"
        f"{cracking:>12}"
        f"{total:>10}"
    )


# ==============================================================
# CLASS IMBALANCE
# ==============================================================

nonzero_counts = [
    count for count in overall_counts.values()
    if count > 0
]

if nonzero_counts:

    largest = max(nonzero_counts)
    smallest = min(nonzero_counts)

    ratio = largest / smallest

    print()
    print("=" * 70)
    print("CLASS BALANCE")
    print("=" * 70)

    print(f"Largest class  : {largest}")
    print(f"Smallest class : {smallest}")
    print(f"Imbalance ratio: {ratio:.2f}:1")


# ==============================================================
# STATUS
# ==============================================================

print()
print("=" * 70)

if grand_total == 0:
    print("STATUS: FAILED - No images were found.")
elif grand_invalid > 0:
    print("STATUS: WARNING - Invalid images were detected.")
else:
    print("STATUS: DATASET VERIFICATION SUCCESSFUL.")

print("=" * 70)