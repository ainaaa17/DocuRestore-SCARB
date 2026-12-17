"""Full-resolution preparation and optional colour reconstruction."""
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps, ImageFilter


def load_full_resolution(source):
    """Read uploaded image without reducing its pixel dimensions."""
    with Image.open(source) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def rotate_quarter_turns(image, clockwise):
    """Rotate in exact 90-degree steps, without interpolation."""
    turns = int(clockwise) % 4
    operations = {
        1: Image.Transpose.ROTATE_270,
        2: Image.Transpose.ROTATE_180,
        3: Image.Transpose.ROTATE_90,
    }
    return image.transpose(operations[turns]) if turns else image


def sharpen_crop(image):
    """Optional modest sharpening for legibility after rectification."""
    return image.filter(ImageFilter.UnsharpMask(radius=0.85, percent=110, threshold=3))


def as_pil(image):
    if isinstance(image, Image.Image):
        return image
    array = np.asarray(image)
    if np.issubdtype(array.dtype, np.floating):
        if array.size and np.nanmax(array) <= 1 and np.nanmin(array) >= 0:
            array = array * 255
    array = np.nan_to_num(array, nan=0, posinf=255, neginf=0)
    array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    return Image.fromarray(array)


def preserve_colours(original, corrected):
    """Transfer the grayscale correction as a shared RGB brightness gain.

    Keep channel ratios where possible. Cap gain uniformly to avoid
    clipping individual channels and changing hue. Saturated pixels may
    remain darker than the grayscale target. Does not alter SCARB.
    """
    source = as_pil(original).convert("RGB")
    target = as_pil(corrected).convert("L")
    if source.size != target.size:
        raise ValueError("Colour reconstruction requires matching dimensions.")
    # Process in strips to avoid several full-resolution float arrays.
    width, height = source.size
    output = Image.new("RGB", source.size)
    original_l = source.convert("L")
    strip = max(1, min(height, 1_000_000 // max(1, width)))
    for y in range(0, height, strip):
        box = (0, y, width, min(y + strip, height))
        rgb = np.asarray(source.crop(box), dtype=np.float32)
        old = np.asarray(original_l.crop(box), dtype=np.float32)
        new = np.asarray(target.crop(box), dtype=np.float32)
        gain = new / np.maximum(old, 1.0)
        # This avoids per-channel clipping and maintains hue.
        gain = np.minimum(gain, 255.0 / np.maximum(rgb.max(axis=2), 1.0))
        out = rgb * gain[:, :, None]
        neutral = rgb.max(axis=2) == rgb.min(axis=2)
        out[neutral] = new[neutral, None]
        output.paste(Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8)), box[:2])
    return output


def image_bytes(image, file_format):
    """Export RGB images without an implicit grayscale conversion."""
    image = as_pil(image)
    output = BytesIO()
    file_format = file_format.upper()
    if file_format in ("JPEG", "PDF"):
        image = image.convert("RGB")
        image.save(output, format=file_format, quality=95, subsampling=0)
    else:
        image.save(output, format=file_format)
    return output.getvalue()


def gentle_lighting_target(original):
    """Estimate broad page illumination without following text or grid lines.

    This is an optional practical filter, not a modification of SCARB.
    A robust bright-percentile estimate on a small preview is smoothed
    before applying bounded gains to the full-resolution luminance.
    """
    from scipy import ndimage as ndi

    gray = as_pil(original).convert("L")
    small = gray.copy()
    small.thumbnail((160, 160), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.float32)
    short = min(a.shape)
    window = max(3, int(round(short * 0.22)) | 1)
    # Bright pixels around text and thin rules estimate the paper surface.
    field = ndi.percentile_filter(a, percentile=85, size=window, mode="nearest")
    field = ndi.gaussian_filter(field, sigma=max(1.5, short * 0.085), mode="nearest")
    # Brighten towards the brighter page areas, without requiring pure white.
    desired = min(245.0, max(225.0, float(np.percentile(field, 90))))
    gain = np.clip(desired / np.maximum(field, 1.0), 1.0, 1.65)
    scale = Image.fromarray(gain.astype(np.float32)).resize(gray.size, Image.Resampling.BILINEAR)
    corrected = np.asarray(gray, dtype=np.float32) * np.asarray(scale, dtype=np.float32)
    return Image.fromarray(np.clip(np.rint(corrected), 0, 255).astype(np.uint8))


def tuned_output(original, corrected, strength, *, gentle=False, colour=True):
    """Blend an output with the source; preserve exact endpoints."""
    amount = float(strength) / 100.0
    if not 0 <= amount <= 1:
        raise ValueError("Restoration strength must be between 0 and 100.")
    source = as_pil(original).convert("RGB" if colour else "L")
    if amount == 0:
        return source
    target = gentle_lighting_target(original) if gentle else as_pil(corrected).convert("L")
    if target.size != source.size:
        raise ValueError("Restoration image dimensions must match the original.")
    output = preserve_colours(original, target) if colour else target
    if amount == 1:
        return output
    return Image.blend(source, output, amount)
