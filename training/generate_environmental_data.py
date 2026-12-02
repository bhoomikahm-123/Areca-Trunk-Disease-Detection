from pathlib import Path
import random
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RAW_DATASET = Path("dataset/raw")

CSV_PATH = Path(
    "dataset/environmental/environmental_data.csv"
)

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

RANDOM_SEED = 42


# ============================================================
# FIND IMAGES
# ============================================================

def find_images(folder):

    return sorted(
        [
            file
            for file in folder.rglob("*")
            if (
                file.is_file()
                and file.suffix.lower()
                in VALID_EXTENSIONS
            )
        ]
    )


# ============================================================
# GENERATE SYNTHETIC WEATHER
# ============================================================

def generate_measurements(rng):
    """
    Generate plausible synthetic environmental values.

    IMPORTANT:
    These are NOT historical measurements from the time
    the photographs were taken.

    They are simulated values used because the dataset
    does not contain historical weather metadata.

    Values are generated independently of disease class.
    """

    # Temperature in Celsius
    temperature = round(
        rng.uniform(20.0, 35.0),
        1
    )

    # Relative humidity percentage
    humidity = round(
        rng.uniform(55.0, 95.0),
        1
    )

    # Rainfall in millimetres
    #
    # Gamma distribution produces more low/moderate rainfall
    # observations and fewer very high observations.
    rainfall = round(
        min(
            rng.gammavariate(1.8, 5.0),
            60.0
        ),
        1
    )

    return (
        temperature,
        humidity,
        rainfall
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "ARECANUT AI - SYNTHETIC ENVIRONMENTAL DATA GENERATOR"
    )
    print("=" * 70)

    rng = random.Random(
        RANDOM_SEED
    )

    records = []

    # --------------------------------------------------------
    # Process all classes
    # --------------------------------------------------------

    for class_name in CLASS_NAMES:

        class_folder = (
            RAW_DATASET
            / class_name
        )

        if not class_folder.exists():

            print(
                f"\nERROR: Missing folder:"
                f" {class_folder}"
            )

            continue

        images = find_images(
            class_folder
        )

        print(
            f"\n{class_name}: "
            f"{len(images)} images"
        )

        for image_path in images:

            (
                temperature,
                humidity,
                rainfall
            ) = generate_measurements(
                rng
            )

            records.append(
                {
                    "image_name":
                        image_path.name,

                    "temperature":
                        temperature,

                    "humidity":
                        humidity,

                    "rainfall":
                        rainfall
                }
            )

    # --------------------------------------------------------
    # Make sure images were found
    # --------------------------------------------------------

    if not records:

        raise RuntimeError(
            "No images were found in dataset/raw."
        )

    dataframe = pd.DataFrame(
        records
    )

    # --------------------------------------------------------
    # Check duplicate image names
    # --------------------------------------------------------

    duplicate_mask = (
        dataframe["image_name"]
        .duplicated(
            keep=False
        )
    )

    if duplicate_mask.any():

        duplicates = dataframe[
            duplicate_mask
        ]

        print(
            "\nDuplicate image names found:"
        )

        print(
            duplicates[
                "image_name"
            ].to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Duplicate image names must be "
            "resolved before generating the "
            "environmental mapping."
        )

    # --------------------------------------------------------
    # Create destination
    # --------------------------------------------------------

    CSV_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    dataframe.to_csv(
        CSV_PATH,
        index=False
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)

    print(
        f"Total records: "
        f"{len(dataframe)}"
    )

    print(
        f"CSV saved to: "
        f"{CSV_PATH}"
    )

    print("\n")
    print("=" * 70)
    print("ENVIRONMENTAL RANGES")
    print("=" * 70)

    print(
        f"Temperature : "
        f"{dataframe['temperature'].min():.1f}"
        f" - "
        f"{dataframe['temperature'].max():.1f} °C"
    )

    print(
        f"Humidity    : "
        f"{dataframe['humidity'].min():.1f}"
        f" - "
        f"{dataframe['humidity'].max():.1f} %"
    )

    print(
        f"Rainfall    : "
        f"{dataframe['rainfall'].min():.1f}"
        f" - "
        f"{dataframe['rainfall'].max():.1f} mm"
    )

    print("\n")
    print("=" * 70)
    print("FIRST 10 RECORDS")
    print("=" * 70)

    print(
        dataframe.head(10).to_string(
            index=False
        )
    )

    print("\n")
    print("=" * 70)
    print("IMPORTANT")
    print("=" * 70)

    print(
        "These environmental measurements are SYNTHETIC."
    )

    print(
        "They are NOT historical measurements "
        "for the photographs."
    )

    print(
        "They must be identified as simulated data "
        "in the project report."
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    main()