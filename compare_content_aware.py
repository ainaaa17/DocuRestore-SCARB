
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball


# ==========================================
# 1. Standard rolling-ball correction
# ==========================================

def correct_shadow(pixels, radius=10):

    inverted = 255.0 - pixels

    background = 255.0 - rolling_ball(
        inverted, radius=radius
    )

    target = np.percentile(background, 90)

    corrected = pixels * target / np.maximum(
        background, 1.0
    )

    return np.clip(corrected, 0, 255)


# ==========================================
# 2. Detect possible document graphics
# ==========================================

def detect_graphics(pixels):

    normalized = pixels / 255.0

    smoothed = ndi.gaussian_filter(
        normalized, sigma=2
    )

    edges = sobel(smoothed)

    threshold = max(
        np.percentile(edges, 95),
        0.02
    )

    edge_mask = edges > threshold

    connected = ndi.binary_closing(
        edge_mask,
        iterations=4
    )

    filled = ndi.binary_fill_holes(connected)

    labels, count = ndi.label(filled)

    sizes = np.bincount(labels.ravel())

    minimum_area = max(
        500,
        int(pixels.size * 0.001)
    )

    valid = sizes >= minimum_area
    valid[0] = False

    graphics_mask = valid[labels]

    soft_mask = ndi.gaussian_filter(
        graphics_mask.astype(np.float32),
        sigma=3
    )

    return np.clip(soft_mask, 0, 1)


# ==========================================
# 3. Content-aware correction
# ==========================================

def content_aware_correction(
        original,
        rolling,
        graphics_mask,
        strength
):

    protection = graphics_mask * strength

    corrected = (
        rolling * (1.0 - protection)
        + original * protection
    )

    return np.clip(corrected, 0, 255)


# ==========================================
# 4. Evaluation metrics
# ==========================================

def measure_quality(image, reference):

    image = np.asarray(
        image, dtype=np.float64
    )

    reference = np.asarray(
        reference, dtype=np.float64
    )

    rmse = np.sqrt(
        np.mean((image - reference) ** 2)
    )

    ssim = structural_similarity(
        reference,
        image,
        data_range=255
    )

    return rmse, ssim


# ==========================================
# 5. Project settings
# ==========================================

project_folder = Path(__file__).resolve().parent

output_folder = (
    project_folder / "content_aware_figures"
)

output_folder.mkdir(
    parents=True,
    exist_ok=True
)

cases = [
    (
        "val",
        "13435.png",
        "Validation improvement case"
    ),
    (
        "test",
        "13649.png",
        "Dark graphics case"
    ),
    (
        "test",
        "13713.png",
        "Typical shadow case"
    ),
    (
        "test",
        "14094.png",
        "Mild shadow case"
    )
]


# ==========================================
# 6. Generate comparison figures
# ==========================================

for split, filename, case_name in cases:

    print(f"\nProcessing {filename}", flush=True)

    image_path = (
        project_folder / "data" / split
        / "img" / filename
    )

    reference_path = (
        project_folder / "data" / split
        / "gt" / filename
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    with Image.open(image_path) as source:

        original = np.asarray(
            source.convert("L"),
            dtype=np.float32
        )

    with Image.open(reference_path) as source:

        reference = np.asarray(
            source.convert("L"),
            dtype=np.float64
        )

    if original.shape != reference.shape:
        raise ValueError(
            f"Dimensions do not match: {filename}"
        )

    print(
        "Calculating rolling-ball correction...",
        flush=True
    )

    rolling = correct_shadow(
        original, radius=10
    )

    print(
        "Detecting possible graphics...",
        flush=True
    )

    graphics_mask = detect_graphics(original)

    coverage = np.mean(graphics_mask) * 100

    print(
        f"Estimated graphics coverage: "
        f"{coverage:.2f}%"
    )

    corrected_025 = content_aware_correction(
        original,
        rolling,
        graphics_mask,
        0.25
    )

    corrected_075 = content_aware_correction(
        original,
        rolling,
        graphics_mask,
        0.75
    )

    methods = [
        ("Original", original),
        ("Rolling-ball (R10)", rolling),
        ("Content-aware (0.25)", corrected_025),
        ("Content-aware (0.75)", corrected_075)
    ]

    print(
        f"\n{'Method':<27}"
        f"{'RMSE':>10}"
        f"{'SSIM':>10}"
    )

    for name, image in methods:

        rmse, ssim = measure_quality(
            image, reference
        )

        print(
            f"{name:<27}"
            f"{rmse:>10.2f}"
            f"{ssim:>10.4f}"
        )

    # Create six-panel figure
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 14)
    )

    fig.suptitle(
        f"{case_name}: {filename}",
        fontsize=20
    )

    panels = [
        ("Original", original),
        ("Detected graphics mask", graphics_mask),
        ("Rolling-ball (R10)", rolling),
        ("Content-aware (0.25)", corrected_025),
        ("Content-aware (0.75)", corrected_075),
        ("Shadow-free reference", reference)
    ]

    for ax, (name, image) in zip(
            axes.ravel(), panels
    ):

        if name == "Detected graphics mask":

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            ax.set_title(
                f"{name}\n"
                f"Coverage: {coverage:.2f}%",
                fontsize=13
            )

        elif name == "Shadow-free reference":

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            ax.set_title(name, fontsize=13)

        else:

            rmse, ssim = measure_quality(
                image, reference
            )

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            ax.set_title(
                f"{name}\n"
                f"RMSE: {rmse:.2f} | "
                f"SSIM: {ssim:.4f}",
                fontsize=13
            )

        ax.axis("off")

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output_path = (
        output_folder
        / f"content_aware_{filename}"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved to: {output_path}")


print("\nAll comparisons completed successfully.")
