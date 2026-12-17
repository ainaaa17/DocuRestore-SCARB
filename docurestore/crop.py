"""Classical document boundary detection and perspective correction."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError


def _area(points):
    x, y = np.asarray(points, dtype=float).T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def _ordered_quad(points):
    """Order a convex quadrilateral clockwise, starting at its top-left."""
    p = np.asarray(points, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Four valid document corners are required.")
    centre = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))]
    p = np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)
    if len(np.unique(p, axis=0)) != 4:
        raise ValueError("Document corners must be distinct.")
    edges = np.roll(p, -1, axis=0) - p
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not (np.all(cross > 0) or np.all(cross < 0)):
        raise ValueError("Document corners must form a convex quadrilateral.")
    return p


def _reduce_hull(hull):
    """Simplify a convex outline to four corners by removing small triangles."""
    p = np.array(hull, dtype=float)
    while len(p) > 4:
        a = p - np.roll(p, 1, axis=0)
        b = np.roll(p, -1, axis=0) - p
        triangles = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        p = np.delete(p, int(np.argmin(triangles)), axis=0)
    return _ordered_quad(p)


def _otsu(gray):
    hist = np.bincount(gray.ravel().astype(np.uint8), minlength=256).astype(float)
    weight = hist.cumsum()
    total = weight[-1]
    moment = (hist * np.arange(256)).cumsum()
    denominator = weight * (total - weight)
    score = np.zeros(256)
    np.divide((moment[-1] * weight - moment * total) ** 2,
              denominator, out=score, where=denominator > 0)
    return int(np.argmax(score))


def detect_document_corners(image):
    """Return proposed (TL, TR, BR, BL) pixel coordinates, or None.

    Detects large quadrilateral regions from intensity and Sobel boundaries.
    A proposal always requires visual confirmation by the user.
    """
    preview = image.convert("L")
    preview.thumbnail((800, 800), Image.Resampling.LANCZOS)
    w, h = preview.size
    if min(w, h) < 40:
        return None
    gray = np.asarray(preview)
    smooth = ndi.gaussian_filter(gray.astype(float), sigma=1.5)
    if np.ptp(np.percentile(smooth, [2, 98])) < 12:
        return None

    gx = ndi.sobel(smooth, axis=1)
    gy = ndi.sobel(smooth, axis=0)
    gradient = np.hypot(gx, gy)
    threshold = max(22.0, float(np.percentile(gradient, 88)))
    edge = gradient >= threshold
    edge = ndi.binary_closing(edge, iterations=3)
    masks = [ndi.binary_fill_holes(edge)]
    for level in {_otsu(gray), int(np.percentile(smooth, 35)),
                  int(np.percentile(smooth, 55)), int(np.percentile(smooth, 70))}:
        for region in (smooth > level, smooth < level):
            closed = ndi.binary_closing(region, iterations=2)
            # Restore the outer pixels so a full-frame component is rejected.
            closed[:2, :] = region[:2, :]
            closed[-2:, :] = region[-2:, :]
            closed[:, :2] = region[:, :2]
            closed[:, -2:] = region[:, -2:]
            masks.append(ndi.binary_fill_holes(closed))

    nearby = ndi.maximum_filter(gradient, size=9)
    best = None
    best_score = -1.0
    frame_area = w * h
    for mask in masks:
        labels, count = ndi.label(mask)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        for label in np.argsort(sizes)[-5:]:
            if not 0.28 * frame_area <= sizes[label] <= 0.96 * frame_area:
                continue
            region = labels == label
            boundary = region & ~ndi.binary_erosion(region)
            ys, xs = np.nonzero(boundary)
            if len(xs) < 4:
                continue
            try:
                points = np.column_stack((xs, ys))
                hull = points[ConvexHull(points).vertices]
                quad = _reduce_hull(hull)
            except (QhullError, ValueError):
                continue
            area = _area(quad)
            hull_area = _area(hull)
            if not 0.28 * frame_area <= area <= 0.95 * frame_area:
                continue
            if area / hull_area < 0.86 or sizes[label] / hull_area < 0.78:
                continue
            # Reject corners touching the photograph border.
            if (np.any(quad[:, 0] <= 2) or np.any(quad[:, 0] >= w - 3)
                    or np.any(quad[:, 1] <= 2) or np.any(quad[:, 1] >= h - 3)):
                continue
            sides = np.roll(quad, -1, axis=0) - quad
            lengths = np.linalg.norm(sides, axis=1)
            if lengths.min() < 0.15 * min(w, h):
                continue
            cosines = np.sum(sides * np.roll(sides, -1, axis=0), axis=1)
            cosines /= lengths * np.roll(lengths, -1)
            if np.max(np.abs(cosines)) > 0.85:
                continue

            # Require boundary evidence along all four sides.
            support = []
            for a, b in zip(quad, np.roll(quad, -1, axis=0)):
                samples = np.linspace(a, b, 60)
                x, y = np.rint(samples).astype(int).T
                support.append(float(np.mean(nearby[y, x] >= 22)))
            if min(support) < 0.35:
                continue
            score = area / frame_area + 0.25 * np.mean(support)
            if score > best_score:
                best_score, best = score, quad
    if best is None:
        return None
    best[:, 0] *= (image.width - 1) / (w - 1)
    best[:, 1] *= (image.height - 1) / (h - 1)
    return tuple(tuple(int(v) for v in point) for point in np.rint(best))


def validate_editor_corners(image, corners):
    """Validate manually edited corners in TL, TR, BR, BL order."""
    p = np.asarray(corners, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Four valid corners are required.")
    if (np.any(p < 0) or np.any(p[:, 0] >= image.width)
            or np.any(p[:, 1] >= image.height)):
        raise ValueError("Document corners are outside the image.")
    edges = np.roll(p, -1, axis=0) - p
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not np.all(cross > 0):
        raise ValueError("Keep the corners in clockwise order without crossing.")
    if np.min(np.linalg.norm(edges, axis=1)) < 32 or _area(p) < 1024:
        raise ValueError("The selected document area is too small.")
    return p


def perspective_crop(image, corners, output_size=None, *, ordered=False):
    """Rectify the selected quadrilateral using a projective transform."""
    p = validate_editor_corners(image, corners) if ordered else _ordered_quad(corners)
    if (np.any(p < 0) or np.any(p[:, 0] >= image.width)
            or np.any(p[:, 1] >= image.height)):
        raise ValueError("Document corners are outside the image.")
    if output_size is None:
        lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        output_size = (round(max(lengths[0], lengths[2])) + 1,
                       round(max(lengths[1], lengths[3])) + 1)
    w, h = map(int, output_size)
    if min(w, h) < 32 or w * h > 40_000_000:
        raise ValueError("Crop size is too small or too large.")
    # A rectangular, pixel-aligned selection needs no resampling.
    x0, y0 = p[0]
    x1, y1 = p[2]
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if (np.array_equal(p, rect) and np.array_equal(p, np.rint(p))
            and (w, h) == (int(x1-x0)+1, int(y1-y0)+1)):
        return image.crop((int(x0), int(y0), int(x1)+1, int(y1)+1))
    target = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    # Pillow expects an inverse mapping from output to source.
    equations, values = [], []
    for (x, y), (u, v) in zip(target, p):
        equations.extend([[x, y, 1, 0, 0, 0, -u*x, -u*y],
                          [0, 0, 0, x, y, 1, -v*x, -v*y]])
        values.extend([u, v])
    coefficients = np.linalg.solve(equations, values)
    return image.transform((w, h), Image.Transform.PERSPECTIVE,
                           coefficients.tolist(), Image.Resampling.BICUBIC)


def outline_preview(image, corners):
    preview = image.convert("RGB")
    preview.thumbnail((700, 700), Image.Resampling.LANCZOS)
    sx = preview.width / image.width
    sy = preview.height / image.height
    p = [(round(x * sx), round(y * sy)) for x, y in corners]
    draw = ImageDraw.Draw(preview)
    draw.line(p + [p[0]], fill="#52745A", width=4)
    for x, y in p:
        draw.ellipse((x-5, y-5, x+5, y+5), fill="#52745A", outline="white", width=1)
    return preview
