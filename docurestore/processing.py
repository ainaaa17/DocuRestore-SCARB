
import time
from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity

from selective_content_aware import (
    correct_shadow,
    detect_graphics,
    selective_correction
)

from morphological_shadow import morphological_correction


# =========================================================
# EXPERIMENTALLY SELECTED PARAMETERS
# =========================================================

BRIGHTNESS_FACTOR = 1.10
ROLLING_RADIUS = 10
MORPHOLOGICAL_KERNEL = 11
MINIMUM_THICKNESS = 30
PROTECTION_STRENGTH = 0.50

METHODS = [
    "Uniform Brightening",
    "Rolling-ball R10",
    "Morphological K11",
    "Proposed SCARB"
]


# =========================================================
# IMAGE LOADING
# =========================================================

def load_image(source):
    """
    Load an uploaded image and correct its EXIF orientation.
    """

    if isinstance(source, Image.Image):
        image = source.copy()

    elif isinstance(source, bytes):
        image = Image.open(BytesIO(source))

    else:
        image = Image.open(source)

    image = ImageOps.exif_transpose(image)

    return image.convert("RGB")


def to_grayscale(image):
    """
    Convert a PIL image into a grayscale NumPy array.
    """

    return np.asarray(
        image.convert("L"),
        dtype=np.float64
    )


def array_to_image(pixels):
    """
    Convert a NumPy array into a downloadable PIL image.
    """

    pixels = np.clip(pixels, 0, 255)

    return Image.fromarray(
        pixels.astype(np.uint8)
    )


# =========================================================
# DOCUMENT ANALYSIS
# =========================================================

def analyse_document(image):
    """
    Analyse basic document characteristics without
    using a ground-truth image.
    """

    pixels = to_grayscale(image)

    height, width = pixels.shape

    background = ndi.gaussian_filter(
        pixels,
        sigma=15
    )

    lighting_variation = float(
        np.percentile(background, 90)
        - np.percentile(background, 10)
    )

    mean_brightness = float(np.mean(pixels))

    contrast = float(np.std(pixels))

    dark_pixel_percentage = float(
        np.mean(pixels < 100) * 100
    )

    graphics_mask = detect_graphics(
        pixels,
        MINIMUM_THICKNESS
    )

    graphics_coverage = float(
        np.mean(graphics_mask) * 100
    )

    return {
        "width": width,
        "height": height,
        "resolution": f"{width} x {height}",
        "megapixels": (width * height) / 1_000_000,
        "mean_brightness": mean_brightness,
        "contrast": contrast,
        "lighting_variation": lighting_variation,
        "dark_pixel_percentage": dark_pixel_percentage,
        "graphics_coverage": graphics_coverage,
        "graphics_mask": graphics_mask
    }


# =========================================================
# RESTORATION ENGINE
# =========================================================

def restore_document(image, method="Proposed SCARB"):
    """
    Restore a document using the selected method.
    """

    if method not in METHODS:
        raise ValueError(
            f"Unsupported restoration method: {method}"
        )

    original = to_grayscale(image)

    graphics_mask = np.zeros(
        original.shape,
        dtype=np.float32
    )

    start_time = time.perf_counter()

    # Method 1: Uniform brightening
    if method == "Uniform Brightening":

        grayscale_image = image.convert("L")

        enhancer = ImageEnhance.Brightness(
            grayscale_image
        )

        corrected = np.asarray(
            enhancer.enhance(BRIGHTNESS_FACTOR),
            dtype=np.float64
        )

    # Method 2: Standard rolling-ball
    elif method == "Rolling-ball R10":

        corrected = correct_shadow(
            original,
            radius=ROLLING_RADIUS
        )

    # Method 3: Morphological correction
    elif method == "Morphological K11":

        corrected = morphological_correction(
            original,
            MORPHOLOGICAL_KERNEL
        )

    # Method 4: Proposed SCARB
    elif method == "Proposed SCARB":

        rolling = correct_shadow(
            original,
            radius=ROLLING_RADIUS
        )

        graphics_mask = detect_graphics(
            original,
            MINIMUM_THICKNESS
        )

        corrected = selective_correction(
            original,
            rolling,
            graphics_mask,
            PROTECTION_STRENGTH
        )

    processing_time = (
        time.perf_counter() - start_time
    )

    corrected = np.clip(corrected, 0, 255)

    corrected_image = array_to_image(corrected)

    height, width = original.shape

    return {
        "method": method,
        "original": image.copy(),
        "original_array": original,
        "corrected": corrected_image,
        "corrected_array": corrected,
        "graphics_mask": graphics_mask,
        "graphics_coverage": float(
            np.mean(graphics_mask) * 100
        ),
        "processing_time": processing_time,
        "width": width,
        "height": height,
        "resolution": f"{width} x {height}"
    }


# =========================================================
# METHOD COMPARISON
# =========================================================

def compare_methods(image):
    """
    Apply all four restoration methods.
    """

    results = {}

    for method in METHODS:

        results[method] = restore_document(
            image,
            method
        )

    return results


# =========================================================
# QUALITY EVALUATION
# =========================================================

def calculate_quality(image, reference):
    """
    Calculate RMSE and SSIM using grayscale images.
    """

    if isinstance(image, Image.Image):
        image = to_grayscale(image)
    else:
        image = np.asarray(image, dtype=np.float64)

    if isinstance(reference, Image.Image):
        reference = to_grayscale(reference)
    else:
        reference = np.asarray(
            reference,
            dtype=np.float64
        )

    if image.shape != reference.shape:
        raise ValueError(
            "Document and reference dimensions must match."
        )

    if image.ndim != 2:
        raise ValueError(
            "Quality evaluation requires grayscale images."
        )

    if min(image.shape) < 7:
        raise ValueError(
            "Images must be at least 7 x 7 pixels for SSIM."
        )

    rmse = float(
        np.sqrt(
            np.mean((image - reference) ** 2)
        )
    )

    ssim = float(
        structural_similarity(
            reference,
            image,
            data_range=255
        )
    )

    return {
        "rmse": rmse,
        "ssim": ssim
    }


def evaluate_restoration(result, reference):
    """
    Compare original and restored document quality.
    """

    original_quality = calculate_quality(
        result["original_array"],
        reference
    )

    corrected_quality = calculate_quality(
        result["corrected_array"],
        reference
    )

    original_rmse = original_quality["rmse"]
    corrected_rmse = corrected_quality["rmse"]

    if original_rmse > 0:

        rmse_improvement = (
            (original_rmse - corrected_rmse)
            / original_rmse
        ) * 100

    else:

        rmse_improvement = None

    ssim_improvement = (
        corrected_quality["ssim"]
        - original_quality["ssim"]
    )

    return {
        "original_rmse": original_rmse,
        "corrected_rmse": corrected_rmse,
        "original_ssim": original_quality["ssim"],
        "corrected_ssim": corrected_quality["ssim"],
        "rmse_improvement": rmse_improvement,
        "ssim_improvement": ssim_improvement
    }


# =========================================================
# GRAPHICAL MASK VISUALISATION
# =========================================================

def create_mask_image(graphics_mask):
    """
    Convert the graphical protection mask into an image.
    """

    mask_pixels = np.clip(
        graphics_mask * 255,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(mask_pixels)


def create_mask_overlay(image, graphics_mask):
    """
    Highlight potential graphical regions in blue.
    """

    original = np.asarray(
        image.convert("RGB"),
        dtype=np.float64
    )

    if original.shape[:2] != graphics_mask.shape:
        raise ValueError(
            "Image and graphics mask dimensions must match."
        )

    blue = np.zeros_like(original)

    blue[:, :, 0] = 37
    blue[:, :, 1] = 99
    blue[:, :, 2] = 235

    alpha = np.clip(
        graphics_mask * 0.45,
        0,
        1
    )[:, :, np.newaxis]

    overlay = (
        original * (1 - alpha)
        + blue * alpha
    )

    return Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    )
