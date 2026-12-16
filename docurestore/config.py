
from pathlib import Path

# ==========================================
# APPLICATION INFORMATION
# ==========================================

APP_NAME = "DocuRestore"

APP_SUBTITLE = (
    "Intelligent Document Restoration"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==========================================
# VALIDATED ALGORITHM PARAMETERS
# ==========================================

RADIUS = 10
MINIMUM_THICKNESS = 30
PROTECTION_STRENGTH = 0.50
BRIGHTNESS_FACTOR = 1.10
KERNEL_SIZE = 11

# ==========================================
# RESTORATION METHODS
# ==========================================

UNIFORM = "Uniform Brightening"
ROLLING = "Rolling-ball R10"
MORPHOLOGICAL = "Morphological K11"
SCARB = "Proposed SCARB"

METHODS = [
    UNIFORM,
    ROLLING,
    MORPHOLOGICAL,
    SCARB
]

METHOD_DESCRIPTIONS = {
    UNIFORM: (
        "Basic global brightness adjustment."
    ),

    ROLLING: (
        "Background estimation using "
        "rolling-ball correction."
    ),

    MORPHOLOGICAL: (
        "Background estimation using "
        "morphological image processing."
    ),

    SCARB: (
        "Selective rolling-ball correction "
        "with graphical content protection."
    )
}

# ==========================================
# APPLICATION NAVIGATION
# ==========================================

PAGES = [
    "Overview",
    "Restore Document",
    "Batch Processing",
    "OCR Extraction",
    "AI Assistant",
    "Research Benchmark",
    "About SCARB"
]

# ==========================================
# IMAGE SETTINGS
# ==========================================

SUPPORTED_FORMATS = [
    "png",
    "jpg",
    "jpeg"
]

MAX_IMAGE_PIXELS = 20_000_000

# ==========================================
# INTERFACE COLOURS
# ==========================================

PRIMARY_COLOR = "#60A5FA"
BACKGROUND_COLOR = "#111827"
SECONDARY_BACKGROUND = "#1F2937"
TEXT_COLOR = "#F3F4F6"

METHOD_COLORS = {
    "Original": "#9CA3AF",
    UNIFORM: "#F59E0B",
    ROLLING: "#64748B",
    MORPHOLOGICAL: "#16A34A",
    "FSENet": "#9333EA",
    SCARB: "#2563EB"
}

# ==========================================
# EXPERIMENTAL RESULT DIRECTORIES
# ==========================================

BENCHMARK_DIR = PROJECT_ROOT / "standardised_benchmark"

BENCHMARK_ANALYSIS_DIR = (
    PROJECT_ROOT / "standardised_analysis"
)

ROI_RESULTS_DIR = (
    PROJECT_ROOT / "extended_roi_evaluation"
)

ROI_ANALYSIS_DIR = (
    PROJECT_ROOT / "extended_roi_analysis"
)

OCR_RESULTS_DIR = (
    PROJECT_ROOT / "extended_ocr_results"
)

OCR_ANALYSIS_DIR = (
    PROJECT_ROOT / "extended_ocr_analysis"
)

ABLATION_RESULTS_DIR = (
    PROJECT_ROOT / "ablation_results"
)

ABLATION_ANALYSIS_DIR = (
    PROJECT_ROOT / "ablation_analysis"
)

STRESS_ANALYSIS_DIR = (
    PROJECT_ROOT / "shadow_stress_analysis"
)

# ==========================================
# OCR CONFIGURATION
# ==========================================

OCR_LANGUAGE = "eng"
OCR_CONFIG = "--oem 3 --psm 3"
