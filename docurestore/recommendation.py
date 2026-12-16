
# =========================================================
# DOCURESTORE RULE-BASED RECOMMENDATION ENGINE
# =========================================================

PRIORITIES = [
    "Automatic Recommendation",
    "Preserve Graphical Content",
    "Improve OCR Readability",
    "General Restoration Quality",
    "Simple Brightness Adjustment"
]


# =========================================================
# HEURISTIC DECISION THRESHOLDS
# These thresholds are provisional application rules.
# They are not validated classification thresholds.
# =========================================================

GRAPHICS_THRESHOLD = 3.0
LOW_LIGHTING_VARIATION = 25.0
HIGH_LIGHTING_VARIATION = 75.0
DARK_BRIGHTNESS_THRESHOLD = 190.0


# =========================================================
# DOCUMENT CHARACTERISTICS
# =========================================================

def classify_lighting(lighting_variation):

    if lighting_variation < LOW_LIGHTING_VARIATION:
        return "Low"

    elif lighting_variation < HIGH_LIGHTING_VARIATION:
        return "Moderate"

    else:
        return "High"


def classify_graphics(graphics_coverage):

    if graphics_coverage < 1.0:
        return "Minimal"

    elif graphics_coverage < GRAPHICS_THRESHOLD:
        return "Limited"

    else:
        return "Potentially graphics-rich"


def classify_brightness(mean_brightness):

    if mean_brightness < 100:
        return "Dark"

    elif mean_brightness < DARK_BRIGHTNESS_THRESHOLD:
        return "Moderate"

    else:
        return "Bright"


# =========================================================
# RECOMMENDATION ENGINE
# =========================================================

def recommend_method(
    analysis,
    priority="Automatic Recommendation"
):

    if priority not in PRIORITIES:
        raise ValueError(
            f"Unsupported restoration priority: {priority}"
        )

    lighting = float(
        analysis["lighting_variation"]
    )

    graphics = float(
        analysis["graphics_coverage"]
    )

    brightness = float(
        analysis["mean_brightness"]
    )

    lighting_level = classify_lighting(lighting)

    graphics_level = classify_graphics(graphics)

    brightness_level = classify_brightness(brightness)

    # -----------------------------------------------------
    # USER-SELECTED PRIORITIES
    # -----------------------------------------------------

    if priority == "Preserve Graphical Content":

        method = "Proposed SCARB"

        reason = (
            "SCARB selectively protects potential graphical "
            "regions during shadow correction. It is suitable "
            "when preserving photographs, charts or shaded "
            "regions is important."
        )

        basis = "User-selected priority"

    elif priority == "Improve OCR Readability":

        method = "Rolling-ball R10"

        reason = (
            "Standard rolling-ball achieved the lowest mean "
            "character error rate in the project's "
            "eight-document OCR experiment."
        )

        basis = "Experimental OCR results"

    elif priority == "General Restoration Quality":

        method = "Morphological K11"

        reason = (
            "Morphological correction achieved better overall "
            "full-image RMSE and SSIM than the other classical "
            "restoration methods in the 37-image evaluation."
        )

        basis = "Experimental full-image results"

    elif priority == "Simple Brightness Adjustment":

        method = "Uniform Brightening"

        reason = (
            "Uniform brightening provides a simple global "
            "brightness adjustment without estimating "
            "the document background."
        )

        basis = "User-selected priority"

    # -----------------------------------------------------
    # AUTOMATIC RECOMMENDATION
    # -----------------------------------------------------

    else:

        basis = "Rule-based document analysis"

        if (
            graphics >= GRAPHICS_THRESHOLD
            and lighting >= LOW_LIGHTING_VARIATION
        ):

            method = "Proposed SCARB"

            reason = (
                "The document contains potential graphical "
                "regions and noticeable lighting variation. "
                "SCARB is recommended to reduce shadows while "
                "limiting excessive correction in these regions."
            )

        elif (
            lighting < LOW_LIGHTING_VARIATION
            and brightness < DARK_BRIGHTNESS_THRESHOLD
        ):

            method = "Uniform Brightening"

            reason = (
                "The document has relatively low lighting "
                "variation but limited overall brightness. "
                "A simple brightness adjustment may be sufficient."
            )

        elif lighting >= HIGH_LIGHTING_VARIATION:

            method = "Morphological K11"

            reason = (
                "The document has strong lighting variation "
                "without substantial detected graphical coverage. "
                "Morphological background correction is recommended "
                "for general restoration."
            )

        else:

            method = "Rolling-ball R10"

            reason = (
                "The document does not strongly match the "
                "specialised graphical or brightness rules. "
                "Standard rolling-ball is suggested as a "
                "general-purpose restoration method."
            )

    # -----------------------------------------------------
    # DOCUMENT WARNINGS
    # -----------------------------------------------------

    warnings = []

    if (
        lighting < LOW_LIGHTING_VARIATION
        and brightness >= DARK_BRIGHTNESS_THRESHOLD
    ):

        warnings.append(
            "The document may already be sufficiently illuminated. "
            "Restoration might not be necessary."
        )

    if graphics >= GRAPHICS_THRESHOLD:

        warnings.append(
            "Detected graphical regions may also contain text, "
            "table lines or shadow boundaries."
        )

    if lighting >= HIGH_LIGHTING_VARIATION:

        warnings.append(
            "Strong lighting variation may indicate uneven "
            "illumination, graphical content or both."
        )

    if method == "Proposed SCARB":

        warnings.append(
            "SCARB may preserve unwanted shadows when "
            "graphical regions are incorrectly detected."
        )

    if method == "Uniform Brightening":

        warnings.append(
            "Uniform brightening may not remove localised "
            "or severe shadows."
        )

    if method == "Morphological K11":

        warnings.append(
            "Morphological correction may excessively brighten "
            "photographs or shaded graphical regions."
        )

    return {
        "recommended_method": method,
        "reason": reason,
        "priority": priority,
        "recommendation_basis": basis,
        "lighting_level": lighting_level,
        "graphics_level": graphics_level,
        "brightness_level": brightness_level,
        "lighting_variation": lighting,
        "graphics_coverage": graphics,
        "mean_brightness": brightness,
        "warnings": warnings,
        "disclaimer": (
            "This recommendation is advisory. It does not "
            "guarantee the best restoration result. Users "
            "can compare methods and select another option."
        )
    }
