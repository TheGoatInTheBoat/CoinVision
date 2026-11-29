"""
Create uniform-white-background versions of the real-world U.S. coin images.

Uses the same coin isolation logic as uniform_bg.py:
GrabCut, largest connected component, morphological cleanup, an estimated
circular boundary, and a lightly feathered mask.

Dependencies:
    pip install opencv-python numpy
"""

from pathlib import Path

import cv2
import numpy as np


# CONFIGURATION

ROOT_DIR = Path(__file__).resolve().parent

COINS_DIR = (
    ROOT_DIR
    / "datasets"
    / "US Coins - Local"
    / "coins"
)

# Input folders containing the manually zoomed real-world coin images.
COIN_FOLDERS = [
    "Nickels - manual zoom",
    "Pennies - manual zoom",
    "Quarters - manual zoom",
]

# Output folder suffix.
OUTPUT_SUFFIX = ", uniform_bg"

# GrabCut and mask settings (matching uniform_bg.py).
GRABCUT_ITERATIONS = 5
GRABCUT_MARGIN = 0.03

MORPH_KERNEL_SIZE = 5
CLOSING_ITERATIONS = 2
OPENING_ITERATIONS = 1

CIRCLE_PADDING = 1.03
MASK_BLUR_SIZE = 5

# White background in OpenCV's BGR color order.
BACKGROUND_COLOR = (255, 255, 255)

# Optionally save masks to inspect segmentation.
SAVE_DEBUG_MASKS = False
DEBUG_DIR = ROOT_DIR / "models" / "real_world_white_bg_debug"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# COIN ISOLATION

def isolate_coin(image: np.ndarray) -> np.ndarray:
    """
    Return a soft mask for the coin using the same segmentation approach
    as uniform_bg.py.
    """
    height, width = image.shape[:2]

    margin_x = int(width * GRABCUT_MARGIN)
    margin_y = int(height * GRABCUT_MARGIN)

    mask = np.zeros((height, width), np.uint8)
    rect = (
        margin_x,
        margin_y,
        width - 2 * margin_x,
        height - 2 * margin_y,
    )

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)


    cv2.grabCut(
        image,
        mask,
        rect,
        background_model,
        foreground_model,
        GRABCUT_ITERATIONS,
        cv2.GC_INIT_WITH_RECT,
    )

    foreground_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    # Keep the largest connected foreground component.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground_mask,
        connectivity=8,
    )

    if count <= 1:
        raise RuntimeError("GrabCut failed to detect foreground.")

    largest_component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    foreground_mask = np.where(
        labels == largest_component,
        255,
        0,
    ).astype(np.uint8)

    # Morphological cleanup.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE),
    )

    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=CLOSING_ITERATIONS,
    )

    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=OPENING_ITERATIONS,
    )

    # Estimate the coin's center and radius from the largest contour.
    contours, _ = cv2.findContours(
        foreground_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        raise RuntimeError("No foreground contour found.")

    largest_contour = max(contours, key=cv2.contourArea)
    (center_x, center_y), radius = cv2.minEnclosingCircle(largest_contour)

    radius *= CIRCLE_PADDING

    # Use a filled circular mask, matching uniform_bg.py.
    circle_mask = np.zeros((height, width), dtype=np.uint8)


    cv2.circle(
        circle_mask,
        (int(center_x), int(center_y)),
        int(radius),
        255,
        thickness=-1,
    )

    # Feather the edge to reduce a harsh cutout boundary.
    blur_size = MASK_BLUR_SIZE
    if blur_size % 2 == 0:
        blur_size += 1

    circle_mask = cv2.GaussianBlur(
        circle_mask,
        (blur_size, blur_size),
        0,
    )

    return circle_mask


# WHITE-BACKGROUND COMPOSITING

def composite_coin_on_white(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isolate the coin and composite it onto a plain white background."""
    height, width = image.shape[:2]

    foreground_mask = isolate_coin(image)
    alpha = foreground_mask.astype(np.float32) / 255.0
    alpha = np.expand_dims(alpha, axis=2)

    white_background = np.full(
        (height, width, 3),
        BACKGROUND_COLOR,
        dtype=np.uint8,
    )

    result = (
        image.astype(np.float32) * alpha
        + white_background.astype(np.float32) * (1.0 - alpha)
    )

    result = np.clip(result, 0, 255).astype(np.uint8)

    return result, foreground_mask


# MAIN PROCESSING

def main() -> None:
    print("=" * 65)
    print("REAL-WORLD COIN CUTOUT: UNIFORM WHITE BACKGROUND")
    print("=" * 65)


    if not COINS_DIR.exists():
        raise FileNotFoundError(f"Coin directory not found: {COINS_DIR}")

    if SAVE_DEBUG_MASKS:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    total_processed = 0
    total_failed = 0

    for folder_name in COIN_FOLDERS:
        input_folder = COINS_DIR / folder_name
        output_folder = COINS_DIR / (folder_name + OUTPUT_SUFFIX)

        if not input_folder.exists():
            print(f"\nWARNING: Input folder not found: {input_folder}")
            continue

        output_folder.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            path
            for path in input_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\nInput:  {input_folder.name}")
        print(f"Output: {output_folder.name}")
        print(f"Images found: {len(image_paths)}")

        for image_path in image_paths:
            relative_path = image_path.relative_to(input_folder)

            try:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

                if image is None:
                    raise RuntimeError("Could not read image.")

                result, mask = composite_coin_on_white(image)

                # Preserve relative subdirectories and original filenames.
                output_path = output_folder / relative_path
                output_path.parent.mkdir(parents=True, exist_ok=True)

                if not cv2.imwrite(str(output_path), result):
                    raise RuntimeError(f"Could not save output: {output_path}")

                if SAVE_DEBUG_MASKS:
                    debug_path = (
                        DEBUG_DIR
                        / folder_name
                        / relative_path.with_suffix(".png")
                    )
                    debug_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(debug_path), mask)

                total_processed += 1
                print(f"Processed: {relative_path}")

            except Exception as error:
                total_failed += 1
                print(f"FAILED: {relative_path} | {error}")

    print("\n" + "=" * 65)
    print("PROCESSING COMPLETE")
    print("=" * 65)
    print(f"Successfully processed: {total_processed}")
    print(f"Failed: {total_failed}")
    print(f"Output suffix: {OUTPUT_SUFFIX}")

    if SAVE_DEBUG_MASKS:
        print(f"Debug masks saved to: {DEBUG_DIR}")


if __name__ == "__main__":
    main()