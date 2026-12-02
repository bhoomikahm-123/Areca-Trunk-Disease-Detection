#preprocessing/segmentation.py
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("dataset/train")

RESULTS_PATH = Path("results/segmentation_samples")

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
# GRABCUT SEGMENTATION
# ============================================================

def grabcut_segment(image):
    """
    Apply GrabCut segmentation to an image.

    Parameters:
        image : OpenCV BGR image

    Returns:
        segmented image
    """

    height, width = image.shape[:2]

    # --------------------------------------------------------
    # Create initial GrabCut mask
    # --------------------------------------------------------

    mask = np.zeros(
        (height, width),
        np.uint8
    )

    # --------------------------------------------------------
    # Rectangle containing most of the object.
    #
    # We leave a small border around the image so GrabCut
    # can treat the border as background.
    # --------------------------------------------------------

    border_x = max(
        int(width * 0.05),
        1
    )

    border_y = max(
        int(height * 0.05),
        1
    )

    rect_width = max(
        width - (2 * border_x),
        1
    )

    rect_height = max(
        height - (2 * border_y),
        1
    )

    rectangle = (
        border_x,
        border_y,
        rect_width,
        rect_height
    )

    # --------------------------------------------------------
    # GrabCut models
    # --------------------------------------------------------

    background_model = np.zeros(
        (1, 65),
        np.float64
    )

    foreground_model = np.zeros(
        (1, 65),
        np.float64
    )

    # --------------------------------------------------------
    # Run GrabCut
    # --------------------------------------------------------

    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    # --------------------------------------------------------
    # Convert mask into binary foreground mask
    #
    # 0 = definite background
    # 2 = probable background
    # 1 = definite foreground
    # 3 = probable foreground
    # --------------------------------------------------------

    binary_mask = np.where(
        (mask == cv2.GC_FGD)
        | (mask == cv2.GC_PR_FGD),
        1,
        0
    ).astype(
        np.uint8
    )

    # --------------------------------------------------------
    # Apply mask
    # --------------------------------------------------------

    segmented = image * binary_mask[:, :, np.newaxis]

    return segmented


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(image_path):

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        raise ValueError(
            f"Unable to read image: "
            f"{image_path}"
        )

    segmented = grabcut_segment(
        image
    )

    return image, segmented


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(image, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:

        raise IOError(
            f"Could not save image: "
            f"{output_path}"
        )


# ============================================================
# TEST SEGMENTATION
# ============================================================

def test_segmentation():

    print("=" * 70)
    print("ARECANUT AI - GRABCUT SEGMENTATION TEST")
    print("=" * 70)

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    for class_name in CLASS_NAMES:

        class_folder = (
            DATASET_PATH
            / class_name
        )

        images = find_images(
            class_folder
        )

        if not images:

            print(
                f"\nNo images found for "
                f"{class_name}"
            )

            continue

        # ----------------------------------------------------
        # Use first image only for testing
        # ----------------------------------------------------

        image_path = images[0]

        print("\n" + "-" * 70)
        print(
            f"CLASS: {class_name}"
        )
        print("-" * 70)

        print(
            f"Input image: "
            f"{image_path}"
        )

        original, segmented = process_image(
            image_path
        )

        # ----------------------------------------------------
        # Save original
        # ----------------------------------------------------

        original_output = (
            RESULTS_PATH
            / f"{class_name}_original.jpg"
        )

        save_image(
            original,
            original_output
        )

        # ----------------------------------------------------
        # Save segmented
        # ----------------------------------------------------

        segmented_output = (
            RESULTS_PATH
            / f"{class_name}_segmented.jpg"
        )

        save_image(
            segmented,
            segmented_output
        )

        # ----------------------------------------------------
        # Print information
        # ----------------------------------------------------

        print(
            f"Original shape: "
            f"{original.shape}"
        )

        print(
            f"Segmented shape: "
            f"{segmented.shape}"
        )

        print(
            f"Original saved: "
            f"{original_output}"
        )

        print(
            f"Segmented saved: "
            f"{segmented_output}"
        )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n")
    print("=" * 70)
    print("GRABCUT TEST COMPLETE")
    print("=" * 70)

    print(
        "\nCheck the generated images in:"
    )

    print(
        RESULTS_PATH
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_segmentation()