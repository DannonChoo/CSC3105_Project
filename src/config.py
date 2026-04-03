
"""Project-wide constants for data paths, preprocessing, and outputs."""

from pathlib import Path

# Input data locations
DATA_GLOB = "data/uwb_dataset_part*.csv"
ENGINEERED_DATA_DIR = Path("data/feature_engineered")
ENGINEERED_DATA_FILE = ENGINEERED_DATA_DIR / "uwb_feature_engineered_dataset.csv"
USE_SAVED_ENGINEERED_DATASET = True

# Output locations
OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "plots"
TABLE_DIR = OUTPUT_DIR / "tables"

# Core dataset columns
TARGET_CLASS_COL = "NLOS"
TARGET_RANGE_COL = "RANGE"
TARGET_SECOND_RANGE_COL = "SECOND_PATH_RANGE"
SPEED_OF_LIGHT_M_PER_NS = 0.299792458
BASE_FEATURE_COLS = [
    "FP_IDX", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE",
    "CIR_PWR", "MAX_NOISE", "RXPACC", "CH", "FRAME_LEN",
    "PREAM_LEN", "BITRATE", "PRFR"
]

# CIR columns are named CIR0 ... CIR1015.
CIR_PREFIX = "CIR"

# Train/test split parameters
TEST_SIZE = 0.3
RANDOM_STATE = 42

# Preprocessing switches used by the data pipeline.
# CIR normalization: divide each CIR tap by RXPACC for per-sample amplitude scaling.
NORMALIZE_CIR_BY_RXPACC = True

# Savitzky-Golay denoising parameters for CIR smoothing.
DENOISE_CIR = True
SAVGOL_WINDOW_LENGTH = 11  # Odd integer for centering
SAVGOL_POLYORDER = 3       # Polynomial order for smoothing

# Outlier handling: IQR clipping multiplier.
OUTLIER_IQR_K = 1.5  # Standard IQR multiplier for outlier threshold

# Optional second-path extraction for analysis plots only (not model inputs).
EXTRACT_SECOND_PATH = True
SECOND_PATH_GUARD_SAMPLES = 10  # Skip immediate first-path lobe
SECOND_PATH_MIN_PROMINENCE = 0.5  # Adaptive based on noise

# Feature scaling flag (currently applied in sklearn pipelines).
SCALE_TABULAR_FEATURES = True

# Plot generation flags
PLOT_CIR_SAMPLES = True
PLOT_OUTLIER_ANALYSIS = True
PLOT_SECOND_PATH = True
VIZ_DPI = 150
