from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.restoration import rolling_ball


def calculate_rmse(image, reference):
    differences = image.astype(np.float64) - reference.astype(np.float64)
    return np.sqrt(np.mean(differences ** 2))


# Open the same validation pair used in the baseline.
val_folder = Path(__file__).resolve().parent / "data" / "val"
filename = "12780.png"

with Image.open(val_folder / "img" / filename) as image:
    shadowed = np.array(image.convert("L"), dtype=np.float32)

with Image.open(val_folder / "gt" / filename) as image:
    reference = np.array(image.convert("L"), dtype=np.float32)

# Estimate the paper brightness around each part of the page.
# Invert first because the page has dark text on a light background.
radius = 20
inverted = 255.0 - shadowed
background = 255.0 - rolling_ball(inverted, radius=radius)

# Use the brighter parts of the input page as the target paper brightness.
target_brightness = np.percentile(background, 90)
corrected = shadowed * target_brightness / np.maximum(background, 1.0)
corrected = np.clip(corrected, 0, 255)

# Use the shadow-free reference only for scoring and display.
original_rmse = calculate_rmse(shadowed, reference)
corrected_rmse = calculate_rmse(corrected, reference)

print(f"Original RMSE:     {original_rmse:.2f}")
print(f"Rolling-ball RMSE: {corrected_rmse:.2f}")

panels = [
    (shadowed, f"Original\nRMSE: {original_rmse:.2f}"),
    (corrected, f"Rolling-ball correction\nRMSE: {corrected_rmse:.2f}"),
    (reference, "Shadow-free reference"),
]

fig, axes = plt.subplots(1, 3, figsize=(13, 6))
for axis, (page, title) in zip(axes, panels):
    axis.imshow(page, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis("off")

plt.tight_layout()
plt.show()