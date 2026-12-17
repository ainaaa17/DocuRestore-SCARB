"""Fixed-configuration, qualitative smartphone evaluation for DocuRestore."""
from pathlib import Path
import csv
import time
import hashlib
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from selective_content_aware import (
    correct_shadow, detect_graphics, selective_correction
)
from morphological_shadow import morphological_correction
from docurestore.image_output import preserve_colours

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "smartphone_test"
OUT = ROOT / "smartphone_results"
METHODS = [
    ("uniform", "Uniform brightening"),
    ("rolling", "Rolling-ball R10"),
    ("morphological", "Morphological K11"),
    ("scarb", "Proposed SCARB"),
]


def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def to_gray(image):
    a = np.asarray(image)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite grayscale result.")
    return Image.fromarray(np.rint(np.clip(a, 0, 255)).astype(np.uint8))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_panel(path, images, titles, heading, caption):
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    for a, im, title in zip(ax.ravel(), images, titles):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(title, fontsize=13)
        a.axis("off")
    fig.suptitle(heading, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.015, caption, ha="center", fontsize=9, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    with (DATA / "manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    references = {
        r["document_id"]: r for r in manifest
        if r["lighting_condition"] == "reference"
    }
    inputs = [r for r in manifest if r["lighting_condition"] != "reference"]
    if len(inputs) != 8 or len(references) != 4:
        raise ValueError("Expected 8 shadowed images and 4 references in the complete dataset.")
    assert len({r["filename"] for r in manifest}) == 12
    for r in manifest:
        p = DATA / r["filename"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Image differs from the supplied dataset: {p.name}")

    for sub in ("grayscale", "colour_visualisation", "comparison_grayscale", "comparison_colour"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    print("=" * 65)
    print("SMARTPHONE EXPERIMENT - 8 INPUTS, 4 METHODS")
    print("Fixed research settings; no crop, resize, sharpening or tuning.")
    print("=" * 65)
    for index, record in enumerate(inputs, 1):
        path = DATA / record["filename"]
        ref = read_rgb(DATA / references[record["document_id"]]["filename"])
        rgb = read_rgb(path)
        gray = rgb.convert("L")
        pixels = np.asarray(gray, dtype=np.float32)
        stem = path.stem
        gray_panels = [ref.convert("L"), gray]
        rgb_panels = [ref, rgb]
        print(f"\n[{index}/8] {path.name}", flush=True)

        for key, label in METHODS:
            start = time.perf_counter()
            if key == "uniform":
                restored = ImageEnhance.Brightness(gray).enhance(1.10)
            elif key == "rolling":
                restored = correct_shadow(pixels, radius=10)
            elif key == "morphological":
                restored = morphological_correction(pixels, 11)
            else:
                rolling = correct_shadow(pixels, radius=10)
                mask = detect_graphics(pixels, 30)
                restored = selective_correction(pixels, rolling, mask, 0.50)
            elapsed = time.perf_counter() - start
            result = to_gray(restored)
            if result.size != gray.size:
                raise ValueError(f"Unexpected output dimensions: {stem} / {label}")
            name = f"{stem}_{key}.png"
            result.save(OUT / "grayscale" / name)
            colour = preserve_colours(rgb, result)
            colour.save(OUT / "colour_visualisation" / name)
            gray_panels.append(result)
            rgb_panels.append(colour)
            rows.append({
                "document_id": record["document_id"],
                "document_type": record["document_type"],
                "lighting_condition": record["lighting_condition"],
                "filename": path.name,
                "method": label,
                "width": gray.width,
                "height": gray.height,
                "processing_time_seconds": round(elapsed, 6),
            })
            print(f"  {label:<25} {elapsed:.4f} s", flush=True)

        titles = ["Lower-shadow reference", "Original shadowed input"] + [m[1] for m in METHODS]
        heading = f'{record["document_id"]} | {record["document_type"].replace("_", " ").title()} | {record["lighting_condition"].title()} shadow'
        save_panel(
            OUT / "comparison_grayscale" / f"{stem}.png", gray_panels, titles,
            heading, "Fixed grayscale research methods. Reference has different framing; visual comparison only."
        )
        save_panel(
            OUT / "comparison_colour" / f"{stem}.png", rgb_panels, titles,
            heading, "Colour reconstruction applied to each grayscale output for display only; not independently benchmarked."
        )

    write_csv(OUT / "smartphone_details.csv", rows)
    summary = []
    for _, label in METHODS:
        subset = [r["processing_time_seconds"] for r in rows if r["method"] == label]
        summary.append({
            "method": label,
            "images": len(subset),
            "mean_processing_time_seconds": round(float(np.mean(subset)), 6),
        })
    write_csv(OUT / "smartphone_summary.csv", summary)
    print("\n" + "=" * 65)
    print("SMARTPHONE EXPERIMENT COMPLETED")
    print(f"Documents: {len(references)} | Shadowed inputs: {len(inputs)} | Evaluations: {len(rows)}")
    for r in summary:
        print(f'{r["method"]:<25} {r["mean_processing_time_seconds"]:.4f} s mean')
    print(f"Results: {OUT}")
    print("RMSE / SSIM not calculated: references are not pixel-aligned.")
    print("Visual quality must be assessed from the saved comparisons.")
    print("=" * 65)


if __name__ == "__main__":
    main()
