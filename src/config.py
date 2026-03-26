
from pathlib import Path

# Update this if your CSV files are moved elsewhere
DATA_GLOB = "data/uwb_dataset_part*.csv"
ENGINEERED_DATA_DIR = Path("data/feature_engineered")
ENGINEERED_DATA_FILE = ENGINEERED_DATA_DIR / "uwb_feature_engineered_dataset.csv"
USE_SAVED_ENGINEERED_DATASET = True

# Output folders
OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "plots"
TABLE_DIR = OUTPUT_DIR / "tables"

# Core columns from the provided dataset
TARGET_CLASS_COL = "NLOS"
TARGET_RANGE_COL = "RANGE"
TARGET_SECOND_RANGE_COL = "SECOND_PATH_RANGE"
SPEED_OF_LIGHT_M_PER_NS = 0.299792458
BASE_FEATURE_COLS = [
    "FP_IDX", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE",
    "CIR_PWR", "MAX_NOISE", "RXPACC", "CH", "FRAME_LEN",
    "PREAM_LEN", "BITRATE", "PRFR"
]

# CIR columns are named CIR0 ... CIR1015
CIR_PREFIX = "CIR"

# Train/test split
TEST_SIZE = 0.3
RANDOM_STATE = 42

# =========================
# Data Preparation Parameters (PDF Data Preparation/Preprocessing)
# =========================
# CIR Normalization: divide by RXPACC for consistent amplitude scaling.
# Justification: Different measurements have different preamble counts (RXPACC),
# which affects raw CIR amplitude. Normalization ensures fair comparison across samples.
NORMALIZE_CIR_BY_RXPACC = True

# Signal Denoising: Savitzky-Golay filter to smooth CIR while preserving edges.
# Justification: UWB signals in NLOS contain multipath reflections and noise.
# Smoothing reduces noise artifacts while preserving peak structure needed for second-path extraction.
DENOISE_CIR = True
SAVGOL_WINDOW_LENGTH = 11  # Odd integer for centering
SAVGOL_POLYORDER = 3       # Polynomial order for smoothing

# Outlier Handling: IQR-based clipping to reduce extreme values' impact.
# Justification: Extreme measurements (hardware glitches, multipath saturation) can skew learning.
# IQR clipping is more robust than z-score for non-normal distributions typical in RF measurements.
OUTLIER_IQR_K = 1.5  # Standard IQR multiplier for outlier threshold

# Feature Engineering: Extract second dominant path for exploratory analysis.
# Justification (PDF LOS/NLOS estimation): The second path helps identify multipath patterns.
# Treated as derived exploratory feature, NOT used as model input (prevents data leakage).
EXTRACT_SECOND_PATH = True  # For analysis/visualization only
SECOND_PATH_GUARD_SAMPLES = 10  # Skip immediate first-path lobe
SECOND_PATH_MIN_PROMINENCE = 0.5  # Adaptive based on noise

# Feature Scaling & Preprocessing
SCALE_TABULAR_FEATURES = True  # StandardScaler for tree-based and linear models

# Visualization
PLOT_CIR_SAMPLES = True     # Visualize raw vs normalized/denoised CIR
PLOT_OUTLIER_ANALYSIS = True  # Show outlier capping effects
PLOT_SECOND_PATH = True     # Show second-path detection on samples
VIZ_DPI = 150               # Plot resolution
