from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance


def calculate_rmse(image, reference_image):
    """Measure the difference in brightness between two images."""
    if image.size != reference_image.size:
        raise ValueError("The image and its reference must have the same size.")

    pixels = np.asarray(image, dtype=np.float64)
    reference_pixels = np.asarray(reference_image, dtype=np.float64)

    differences = pixels - reference_pixels
    return np.sqrt(np.mean(differences ** 2))


# Step 1: Find the validation pair.
project_folder = Path(__file__).resolve().parent
val_folder = project_folder / "data" / "val"
filename = "12780.png"

# Step 2: Open both images in grayscale.
with Image.open(val_folder / "img" / filename) as image:
    shadowed = image.convert("L")

with Image.open(val_folder / "gt" / filename) as image:
    reference = image.convert("L")

# Step 3: Brighten the shadowed image by 10%.
brightness_factor = 1.10
brightened = ImageEnhance.Brightness(shadowed).enhance(brightness_factor)

# Step 4: Compare each image with the same shadow-free reference.
original_rmse = calculate_rmse(shadowed, reference)
brightened_rmse = calculate_rmse(brightened, reference)

print(f"Validation image: {filename}")
print(f"Original RMSE:    {original_rmse:.2f}")
print(f"Brightened RMSE:  {brightened_rmse:.2f}")

# Step 5: Display all three images on the same brightness scale.
panels = [
    (shadowed, f"Original\nRMSE: {original_rmse:.2f}"),
    (brightened, f"Brightened by 10%\nRMSE: {brightened_rmse:.2f}"),
    (reference, "Shadow-free reference"),
]

fig, axes = plt.subplots(1, 3, figsize=(13, 6))

for axis, (page, title) in zip(axes, panels):
    axis.imshow(page, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis("off")

plt.tight_layout()
plt.show()