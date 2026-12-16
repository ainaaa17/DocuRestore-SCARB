from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

project_folder = Path(__file__).resolve().parent
val_folder = project_folder / "data" / "val"
filename = "12780.png"

fig, axes = plt.subplots(1, 2, figsize=(10, 6))

for axis, folder, title in zip(
    axes,
    ["img", "gt"],
    ["Input: page with shadow", "Reference: shadow-free page"],
):
    with Image.open(val_folder / folder / filename) as image:
        axis.imshow(image.convert("RGB"))
    axis.set_title(title)
    axis.axis("off")

plt.tight_layout()
plt.show()