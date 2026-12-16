from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from skimage.restoration import rolling_ball


def rmse(image, reference):
    difference = np.asarray(image, dtype=np.float64) - reference
    return np.sqrt(np.mean(difference ** 2))


def correct_shadow(image, radius):
    inverted = 255.0 - image
    background = 255.0 - rolling_ball(inverted, radius=radius)
    target = np.percentile(background, 90)
    corrected = image * target / np.maximum(background, 1.0)
    return np.clip(corrected, 0, 255)


# Use only the validation folders.
val_folder = Path(__file__).resolve().parent / "data" / "val"
image_paths = sorted((val_folder / "img").glob("*.png"))

if len(image_paths) != 10:
    raise ValueError(f"Expected 10 PNGs in val/img. Found {len(image_paths)}.")

# A brightness factor of 1.00 keeps the original brightness.
brightness_scores = {factor: [] for factor in [1.00, 1.02, 1.05, 1.10]}
radius_scores = {radius: [] for radius in [10, 20, 30]}

for index, path in enumerate(image_paths, start=1):
    print(f"Processing {index}/10: {path.name}", flush=True)

    with Image.open(path) as source:
        page = source.convert("L")

    with Image.open(val_folder / "gt" / path.name) as source:
        reference = np.asarray(source.convert("L"), dtype=np.float64)

    pixels = np.asarray(page, dtype=np.float32)
    if pixels.shape != reference.shape:
        raise ValueError(f"Image dimensions do not match for {path.name}.")

    for factor, scores in brightness_scores.items():
        brightened = ImageEnhance.Brightness(page).enhance(factor)
        scores.append(rmse(brightened, reference))

    for radius, scores in radius_scores.items():
        corrected = correct_shadow(pixels, radius)
        scores.append(rmse(corrected, reference))

print("\nUniform brightening — average RMSE")
for factor, scores in brightness_scores.items():
    print(f"Factor {factor:.2f}: {np.mean(scores):.2f}")

print("\nRolling-ball correction — average RMSE")
for radius, scores in radius_scores.items():
    print(f"Radius {radius}: {np.mean(scores):.2f}")

best_factor = min(brightness_scores, key=lambda f: np.mean(brightness_scores[f]))
best_radius = min(radius_scores, key=lambda r: np.mean(radius_scores[r]))

print(f"\nSelected brightness factor: {best_factor:.2f}")
print(f"Selected rolling-ball radius: {best_radius} pixels")