import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from skimage.metrics import structural_similarity
from skimage.restoration import rolling_ball


def correct_shadow(pixels, radius):
    # Use the same correction as validate_settings.py.
    inverted = 255.0 - pixels
    background = 255.0 - rolling_ball(inverted, radius=radius)
    target = np.percentile(background, 90)
    corrected = pixels * target / np.maximum(background, 1.0)
    return np.clip(corrected, 0, 255)


def measure_quality(image, reference):
    image = np.asarray(image, dtype=np.float64)
    difference = image - reference
    rmse = np.sqrt(np.mean(difference ** 2))
    ssim = structural_similarity(reference, image, data_range=255)
    return rmse, ssim


project_folder = Path(__file__).resolve().parent
test_folder = project_folder / "data" / "test"
image_paths = sorted((test_folder / "img").glob("*.png"))

if len(image_paths) != 50:
    raise ValueError(f"Expected 50 PNG files in data/test/img. Found {len(image_paths)}.")

# Fixed using the 10 validation pairs.
brightness_factor = 1.10
radius = 10
rows = []

for index, path in enumerate(image_paths, start=1):
    print(f"Processing {index}/50: {path.name}", flush=True)

    with Image.open(path) as source:
        page = source.convert("L")

    with Image.open(test_folder / "gt" / path.name) as source:
        reference = np.asarray(source.convert("L"), dtype=np.float64)

    original = np.asarray(page, dtype=np.float32)
    if original.shape != reference.shape:
        raise ValueError(f"Image dimensions do not match for {path.name}.")

    uniform = ImageEnhance.Brightness(page).enhance(brightness_factor)
    rolling = correct_shadow(original, radius)

    row = {"filename": path.name}
    for method, image in [
        ("original", original),
        ("uniform", uniform),
        ("rolling", rolling),
    ]:
        rmse, ssim = measure_quality(image, reference)
        row[f"{method}_rmse"] = rmse
        row[f"{method}_ssim"] = ssim

    rows.append(row)

# Save one row per test page.
output_path = project_folder / "test_results.csv"
with output_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("\nFINAL RESULTS — 50 TEST PAGES")
print(f"{'Method':<22} {'Mean RMSE':>10} {'Mean SSIM':>10}")

for method, label in [
    ("original", "Original"),
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball"),
]:
    mean_rmse = np.mean([row[f"{method}_rmse"] for row in rows])
    mean_ssim = np.mean([row[f"{method}_ssim"] for row in rows])
    print(f"{label:<22} {mean_rmse:>10.2f} {mean_ssim:>10.4f}")

rmse_wins = sum(row["rolling_rmse"] < row["uniform_rmse"] for row in rows)
ssim_wins = sum(row["rolling_ssim"] > row["uniform_ssim"] for row in rows)

print(f"\nRolling-ball had lower RMSE than uniform on {rmse_wins}/50 pages.")
print(f"Rolling-ball had higher SSIM than uniform on {ssim_wins}/50 pages.")
print(f"Results saved to: {output_path}")