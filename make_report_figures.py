import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance
from skimage.restoration import rolling_ball


# Use the same settings as the final test.
def correct_shadow(pixels, radius=10):
    inverted = 255.0 - pixels
    background = 255.0 - rolling_ball(inverted, radius=radius)
    target = np.percentile(background, 90)
    corrected = pixels * target / np.maximum(background, 1.0)
    return np.clip(corrected, 0, 255)


project = Path(__file__).resolve().parent
test_folder = project / "data" / "test"
output_folder = project / "report_figures"
output_folder.mkdir(exist_ok=True)

# Read the scores already recorded during the final test.
with (project / "test_results.csv").open(newline="", encoding="utf-8-sig") as file:
    results = {row["filename"]: row for row in csv.DictReader(file)}

examples = [
    ("13713.png", "Figure 1", "Typical result", "figure_1_typical.png"),
    ("13649.png", "Figure 2", "Weakest result", "figure_2_weakest.png"),
    ("14094.png", "Figure 3", "Mild shadow case", "figure_3_mild_shadow.png"),
]

for filename, figure_number, description, output_name in examples:
    with Image.open(test_folder / "img" / filename) as image:
        page = image.convert("L")

    with Image.open(test_folder / "gt" / filename) as image:
        reference = image.convert("L")

    original = np.asarray(page, dtype=np.float32)
    uniform = ImageEnhance.Brightness(page).enhance(1.10)
    rolling = correct_shadow(original)
    scores = results[filename]

    panels = [
        ("Original", original, "original"),
        ("Uniform brightening (1.10)", uniform, "uniform"),
        ("Rolling-ball (10 pixels)", rolling, "rolling"),
        ("Shadow-free reference", reference, None),
    ]

    # A 2-by-2 layout keeps each page large enough to see in Word.
    fig, axes = plt.subplots(2, 2, figsize=(8, 10), constrained_layout=True)
    fig.suptitle(f"{figure_number}. {description} for {filename}", fontsize=15)

    for axis, (title, image, method) in zip(axes.flat, panels):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        if method is not None:
            rmse = float(scores[f"{method}_rmse"])
            ssim = float(scores[f"{method}_ssim"])
            title += f"\nRMSE {rmse:.2f}  |  SSIM {ssim:.4f}"
        axis.set_title(title, fontsize=10)
        axis.axis("off")

    output_path = output_folder / output_name
    fig.savefig(output_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_path}")