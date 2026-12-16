
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball


# Estimate background
def estimate_background(pixels, radius):
    inverted = 255.0 - pixels

    background = 255.0 - rolling_ball(
        inverted, radius=radius
    )

    return background


# Correct uneven lighting
def correct_with_background(pixels, background):
    target = np.percentile(background, 90)

    corrected = pixels * target / np.maximum(
        background, 1.0
    )

    return np.clip(corrected, 0, 255)


# Calculate RMSE and SSIM
def measure_quality(image, reference):
    image = np.asarray(image, dtype=np.float64)

    difference = image - reference

    rmse = np.sqrt(np.mean(difference ** 2))

    ssim = structural_similarity(
        reference,
        image,
        data_range=255
    )

    return rmse, ssim


# Project folders
project_folder = Path(__file__).resolve().parent

test_folder = project_folder / "data" / "test"

output_folder = project_folder / "multiscale_figures"

output_folder.mkdir(exist_ok=True)


# Images selected for visual comparison
examples = [
    ("13713.png", "Typical shadow case"),
    ("13649.png", "Dark graphics case"),
    ("14094.png", "Mild shadow case")
]


# Process selected images
for filename, description in examples:

    print(f"\nProcessing {filename}", flush=True)

    with Image.open(
        test_folder / "img" / filename
    ) as source:
        page = source.convert("L")

    with Image.open(
        test_folder / "gt" / filename
    ) as source:
        reference = np.asarray(
            source.convert("L"),
            dtype=np.float64
        )

    original = np.asarray(
        page, dtype=np.float32
    )

    if original.shape != reference.shape:
        raise ValueError(
            f"Image dimensions do not match: {filename}"
        )

    # Uniform brightening
    uniform = np.asarray(
        ImageEnhance.Brightness(page).enhance(1.10),
        dtype=np.float32
    )

    # Estimate three backgrounds
    print("Estimating radius 10...", flush=True)
    bg10 = estimate_background(original, 10)

    print("Estimating radius 20...", flush=True)
    bg20 = estimate_background(original, 20)

    print("Estimating radius 30...", flush=True)
    bg30 = estimate_background(original, 30)

    # Original rolling-ball method
    rolling = correct_with_background(
        original, bg10
    )

    # Multi-scale 10+20
    bg_10_20 = (
        0.75 * bg10
        + 0.25 * bg20
    )

    multi_10_20 = correct_with_background(
        original, bg_10_20
    )

    # Multi-scale equal
    bg_equal = (
        bg10 + bg20 + bg30
    ) / 3

    multi_equal = correct_with_background(
        original, bg_equal
    )

    # Images for comparison
    outputs = [
        ("Original", original),
        ("Uniform brightening", uniform),
        ("Rolling-ball (R10)", rolling),
        ("Multi-scale 10+20", multi_10_20),
        ("Multi-scale equal", multi_equal),
        ("Shadow-free reference", reference)
    ]

    # Create six-panel comparison
    fig, axes = plt.subplots(
        2, 3, figsize=(18, 16)
    )

    fig.suptitle(
        f"{description}: {filename}",
        fontsize=22
    )

    print(
        f"\n{'Method':<25}"
        f"{'RMSE':>10}"
        f"{'SSIM':>10}"
    )

    for ax, (label, image) in zip(
        axes.flat, outputs
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        if label == "Shadow-free reference":
            ax.set_title(label, fontsize=15)

        else:
            rmse, ssim = measure_quality(
                image, reference
            )

            ax.set_title(
                f"{label}\n"
                f"RMSE: {rmse:.2f} | "
                f"SSIM: {ssim:.4f}",
                fontsize=15
            )

            print(
                f"{label:<25}"
                f"{rmse:>10.2f}"
                f"{ssim:>10.4f}"
            )

        ax.axis("off")

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    # Save comparison figure
    output_path = (
        output_folder
        / f"comparison_{Path(filename).stem}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved to: {output_path}")


print("\nAll comparisons completed successfully.")
