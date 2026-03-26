
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks

from config import (
    DATA_GLOB, TARGET_CLASS_COL, TARGET_RANGE_COL, BASE_FEATURE_COLS, CIR_PREFIX,
    NORMALIZE_CIR_BY_RXPACC, DENOISE_CIR, SAVGOL_WINDOW_LENGTH, SAVGOL_POLYORDER,
    OUTLIER_IQR_K, EXTRACT_SECOND_PATH, SECOND_PATH_GUARD_SAMPLES, SECOND_PATH_MIN_PROMINENCE,
    TARGET_SECOND_RANGE_COL, SPEED_OF_LIGHT_M_PER_NS, ENGINEERED_DATA_FILE,
)


def load_all_parts(data_glob: str = DATA_GLOB) -> pd.DataFrame:
    paths = sorted(glob.glob(data_glob))
    if not paths:
        # fallback: search one folder above the project package
        alt = str(Path("..") / data_glob)
        paths = sorted(glob.glob(alt))
    if not paths:
        raise FileNotFoundError(
            f"No CSV files matched {data_glob!r}. Put the dataset files next to this project "
            f"folder or update DATA_GLOB in config.py."
        )

    parts = []
    for i, path in enumerate(paths, start=1):
        df = pd.read_csv(path)
        meta = pd.DataFrame({
            "environment_id": np.full(len(df), i, dtype=int),
            "source_file": np.full(len(df), os.path.basename(path), dtype=object),
        })
        df = pd.concat([df.reset_index(drop=True), meta], axis=1)
        parts.append(df)

    full = pd.concat(parts, ignore_index=True).copy()
    return full


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rigorous data cleaning per PDF Data Preparation / Preprocessing.
    
    Steps:
    1. Force numeric type coercion (detect measurement errors)
    2. Check and document null values (PDF: decide need for data cleaning)
    3. Drop duplicates (randomized samples should not repeat)
    4. Median imputation for missing values (robust to outliers)
    5. Ensure label integrity 0/1
    """
    df = df.copy()
    initial_rows = len(df)

    # Force numeric columns where possible
    for col in df.columns:
        if col in ["source_file"]:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Check for nulls and document (PDF: "Decide the need for data cleaning?")
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if len(null_cols) > 0:
        print(f"Null values detected in {len(null_cols)} columns:")
        print(null_cols.to_dict())

    # Drop exact duplicates (PDF: dataset is randomized to prevent overfitting to places)
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dedup_rows = before_dedup - len(df)
    if dedup_rows > 0:
        print(f"Dropped {dedup_rows} duplicate rows.")

    # Median imputation for numeric columns (robust to outliers)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Ensure label column is integer 0/1
    df[TARGET_CLASS_COL] = df[TARGET_CLASS_COL].round().astype(int)

    print(f"Cleaned: {initial_rows} rows -> {len(df)} rows")
    return df


def get_cir_columns(df: pd.DataFrame) -> list[str]:
    cir_cols = [c for c in df.columns if c.startswith(CIR_PREFIX) and c[len(CIR_PREFIX):].isdigit()]
    # Keep them numerically ordered
    cir_cols = sorted(cir_cols, key=lambda x: int(x.replace(CIR_PREFIX, "")))
    return cir_cols


def normalize_cir(df: pd.DataFrame, cir_cols: list[str]) -> pd.DataFrame:
    """
    Normalize CIR by RXPACC (preamble count).
    
    Justification (PDF context): UWB measurements have variable preamble counts (RXPACC).
    Raw CIR amplitudes scale with RXPACC; normalization enables fair comparison across samples.
    This matches signal processing best practices for receiver sensitivity analysis.
    """
    if not NORMALIZE_CIR_BY_RXPACC:
        return df
    
    df = df.copy()
    print("Normalizing CIR by RXPACC...")
    rxpacc = df["RXPACC"].to_numpy(dtype=float)
    rxpacc = np.where(rxpacc > 0, rxpacc, 1.0)  # Avoid division by zero
    
    for col in cir_cols:
        df[col] = df[col] / rxpacc
    
    return df


def denoise_cir(df: pd.DataFrame, cir_cols: list[str]) -> pd.DataFrame:
    """
    Apply Savitzky-Golay filter to CIR data.
    
    Justification (PDF context): NLOS multipath and measurement noise require signal smoothing.
    Savitzky-Golay preserves peak structure (critical for LOS/NLOS classification and 
    second-path detection) while reducing noise. Window=11, polyorder=3 balances smoothing and fidelity.
    """
    if not DENOISE_CIR:
        return df
    
    df = df.copy()
    print(f"Denoising CIR with Savitzky-Golay (window={SAVGOL_WINDOW_LENGTH}, polyorder={SAVGOL_POLYORDER})...")
    
    cir_array = df[cir_cols].to_numpy(dtype=float)
    cir_array = savgol_filter(cir_array, window_length=SAVGOL_WINDOW_LENGTH, polyorder=SAVGOL_POLYORDER, axis=1)
    cir_array = np.clip(cir_array, a_min=0, a_max=None)  # Ensure non-negative
    
    for i, col in enumerate(cir_cols):
        df[col] = cir_array[:, i]
    
    return df


def extract_second_path_exploratory(
    row: pd.Series, cir_cols: list[str], fp_idx_col: str = "FP_IDX"
) -> pd.Series:
    """
    Extract the second dominant path index and amplitude for exploratory analysis.
    
    Justification (PDF LOS/NLOS estimation): The second dominant path reveals multipath 
    propagation patterns. By design, this is NOT used as a model input (prevents leakage).
    Used only for visualization and interpretation of channel structure.
    
    Returns NaN if no second path found (SP_FOUND=0).
    """
    cir = row[cir_cols].to_numpy(dtype=float)
    fp = int(row[fp_idx_col])
    L = len(cir)
    
    # Start search after FP + guard to avoid first-path ringing
    search_start = min(fp + SECOND_PATH_GUARD_SAMPLES, L - 1)
    x = cir[search_start:]
    
    # Adaptive prominence detection
    prominence = SECOND_PATH_MIN_PROMINENCE
    stdev_noise = row.get("STDEV_NOISE", np.nan)
    rxpacc = float(row.get("RXPACC", 1.0))
    if np.isfinite(stdev_noise) and rxpacc > 0:
        prominence = max(prominence, 6.0 * stdev_noise / rxpacc)
    
    try:
        peaks, props = find_peaks(x, prominence=prominence, distance=8)
    except Exception:
        return pd.Series({
            "sp_found": 0,
            "sp_idx": np.nan,
            "sp_amp": np.nan,
            "sp_delay_ns": np.nan,
        })
    
    if len(peaks) == 0:
        return pd.Series({
            "sp_found": 0,
            "sp_idx": np.nan,
            "sp_amp": np.nan,
            "sp_delay_ns": np.nan,
        })
    
    # Select most prominent peak
    best = int(np.argmax(props["prominences"]))
    sp_idx = search_start + int(peaks[best])
    sp_amp = float(cir[sp_idx])
    delay_ns = float(sp_idx - fp)
    
    return pd.Series({
        "sp_found": 1,
        "sp_idx": sp_idx,
        "sp_amp": sp_amp,
        "sp_delay_ns": delay_ns,
    })


def apply_outlier_capping(df: pd.DataFrame, iqr_k: float = OUTLIER_IQR_K) -> Tuple[pd.DataFrame, dict]:
    """
    Apply IQR-based outlier capping per PDF Data Preparation / Preprocessing.
    
    Justification: Extreme measurements (hardware glitches, saturation) can skew learning.
    IQR clipping is more robust than z-score for non-normal RF distributions.
    Bounds fit on entire dataset; clipping applied uniformly (train/test consistency).
    
    Returns (df_capped, bounds_dict) for reproducibility and reporting.
    """
    df = df.copy()
    
    # Select numeric columns to cap (exclude IDs and targets)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cap_cols = [c for c in numeric_cols if c not in 
                [TARGET_CLASS_COL, TARGET_RANGE_COL, "environment_id", "source_file"]]
    
    bounds = {}
    for col in cap_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_k * iqr
        upper = q3 + iqr_k * iqr
        bounds[col] = (lower, upper)
        df[col] = df[col].clip(lower, upper)
    
    return df, bounds


def _safe_window(arr: np.ndarray, center: int, radius: int) -> np.ndarray:
    start = max(0, center - radius)
    end = min(len(arr), center + radius + 1)
    return arr[start:end]


def _top_two_peak_indices(arr: np.ndarray) -> tuple[int, int]:
    if len(arr) == 0:
        return -1, -1
    first = int(np.argmax(arr))
    temp = arr.copy()
    # suppress a neighborhood around the first peak so second peak is distinct
    left = max(0, first - 8)
    right = min(len(temp), first + 9)
    temp[left:right] = -np.inf
    second = int(np.argmax(temp)) if np.isfinite(temp).any() else -1
    return first, second


def add_interpretable_cir_features(df: pd.DataFrame, cir_cols: list[str], fp_idx_col: str = "FP_IDX") -> pd.DataFrame:
    """
    Add interpretable CIR-derived features per PDF Data Preparation / Preprocessing.
    
    Includes: energy windows, rise/decay time, skewness/kurtosis, peak ratios.
    These capture signal characteristics relevant to LOS vs NLOS discrimination.
    Designed to reduce reliance on raw 1016 CIR samples while preserving discriminative power.
    """
    df = df.copy()
    X = df[cir_cols].to_numpy(dtype=float)
    fp = df[fp_idx_col].to_numpy(dtype=int)
    n, L = X.shape
    
    # Global statistics (vectorized)
    total_power = np.sum(X**2, axis=1) + 1e-12
    max_amp = np.max(X, axis=1)
    df["snr_fp"] = 20 * np.log10((df["FP_AMP1"] + 1e-6) / (df["STDEV_NOISE"] + 1e-6))
    df["fp_to_total_pwr_ratio"] = (df["FP_AMP1"]**2) / (total_power + 1e-12)
    
    # Energy windows after FP (PDF context: energy concentration reveals multipath)
    for w in [16, 32, 64]:
        e_win = np.zeros(n)
        for i in range(n):
            s, e = int(fp[i]), min(int(fp[i]) + w, L)
            e_win[i] = np.sum(X[i, s:e]**2)
        df[f"energy_fp_{w}"] = e_win
        df[f"energy_fp_{w}_ratio"] = e_win / total_power
    
    # Peak proximity & ratios (detect multipath separation)
    peak1_idx = np.argmax(X, axis=1)
    peak1_val = X[np.arange(n), peak1_idx]
    temp = X.copy()
    for i in range(n):
        left, right = max(0, int(peak1_idx[i]) - 8), min(L, int(peak1_idx[i]) + 9)
        temp[i, left:right] = -np.inf
    peak2_idx = np.argmax(temp, axis=1)
    peak2_val = temp[np.arange(n), peak2_idx]
    
    df["peak_gap_idx"] = peak2_idx - peak1_idx
    df["peak2_to_peak1_ratio"] = (peak2_val + 1e-9) / (peak1_val + 1e-9)
    df["max_amp_to_pwr"] = (max_amp**2) / total_power
    
    return df


def build_feature_table(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Build feature table for supervised learning with rigorous data preparation.
    
    PDF Implementation:
    - Feature extraction from CIR (PDF: data mining algorithms need meaningful inputs)
    - Data reduction via engineered statistics vs full 1016-tap CIR
    - Explicit two-path outputs: PATH_PAIR_CLASS and SECOND_PATH_RANGE
    
    Returns: (feature_table, metadata_dict) for tracking and reproducibility.
    """
    df = df.copy()
    cir_cols = get_cir_columns(df)

    if not cir_cols:
        raise ValueError("No CIR columns found.")

    print(f"\nBuilding feature table from {len(cir_cols)} CIR columns and {len(BASE_FEATURE_COLS)} base features...")
    
    cir = df[cir_cols].to_numpy(dtype=float)
    n, m = cir.shape
    fp_idx = df["FP_IDX"].round().astype(int).clip(0, m - 1).to_numpy()

    # === PHASE 1: Global CIR Statistics ===
    cir_mean = cir.mean(axis=1)
    cir_std = cir.std(axis=1)
    cir_min = cir.min(axis=1)
    cir_max = cir.max(axis=1)
    cir_median = np.median(cir, axis=1)
    cir_q25 = np.quantile(cir, 0.25, axis=1)
    cir_q75 = np.quantile(cir, 0.75, axis=1)
    cir_energy = np.sum(cir ** 2, axis=1)
    cir_abs_sum = np.sum(np.abs(cir), axis=1)

    # === PHASE 2: Peak Detection & Localization ===
    global_peak_idx = np.argmax(cir, axis=1)
    global_peak_val = cir[np.arange(n), global_peak_idx]
    fp_signal_value = cir[np.arange(n), fp_idx]
    fp_to_global_peak_lag = global_peak_idx - fp_idx

    # Top two distinct peaks (multipath signature)
    peak1_idx = np.argmax(cir, axis=1)
    peak1_val = cir[np.arange(n), peak1_idx]
    temp = cir.copy()
    for i in range(n):
        left = max(0, int(peak1_idx[i]) - 8)
        right = min(m, int(peak1_idx[i]) + 9)
        temp[i, left:right] = -np.inf
    peak2_idx = np.argmax(temp, axis=1)
    peak2_val = temp[np.arange(n), peak2_idx]
    peak_gap_idx = peak2_idx - peak1_idx
    peak2_to_peak1_ratio = (peak2_val + 1e-9) / (peak1_val + 1e-9)

    # === PHASE 3: Local Window Features (around first path) ===
    pre_fp_mean = np.zeros(n)
    pre_fp_max = np.zeros(n)
    local_fp_mean = np.zeros(n)
    local_fp_max = np.zeros(n)
    post_fp_mean = np.zeros(n)
    post_fp_max = np.zeros(n)
    post_pre_energy_ratio = np.zeros(n)

    for i in range(n):
        sig = cir[i]
        fp = int(fp_idx[i])

        pre_win = sig[max(0, fp - 20): max(0, fp)]
        local_win = sig[max(0, fp - 12): min(m, fp + 13)]
        post_win = sig[min(m, fp + 1): min(m, fp + 41)]

        if len(pre_win) == 0:
            pre_win = np.array([0.0])
        if len(local_win) == 0:
            local_win = np.array([0.0])
        if len(post_win) == 0:
            post_win = np.array([0.0])

        pre_fp_mean[i] = pre_win.mean()
        pre_fp_max[i] = pre_win.max()
        local_fp_mean[i] = local_win.mean()
        local_fp_max[i] = local_win.max()
        post_fp_mean[i] = post_win.mean()
        post_fp_max[i] = post_win.max()
        post_pre_energy_ratio[i] = (np.sum(post_win ** 2) + 1e-9) / (np.sum(pre_win ** 2) + 1e-9)

    engineered = pd.DataFrame({
        "cir_mean": cir_mean,
        "cir_std": cir_std,
        "cir_min": cir_min,
        "cir_max": cir_max,
        "cir_median": cir_median,
        "cir_q25": cir_q25,
        "cir_q75": cir_q75,
        "cir_energy": cir_energy,
        "cir_abs_sum": cir_abs_sum,
        "cir_global_peak_idx": global_peak_idx,
        "cir_global_peak_val": global_peak_val,
        "fp_signal_value": fp_signal_value,
        "fp_to_global_peak_lag": fp_to_global_peak_lag,
        "pre_fp_mean": pre_fp_mean,
        "pre_fp_max": pre_fp_max,
        "local_fp_mean": local_fp_mean,
        "local_fp_max": local_fp_max,
        "post_fp_mean": post_fp_mean,
        "post_fp_max": post_fp_max,
        "post_pre_energy_ratio": post_pre_energy_ratio,
        "peak1_idx": peak1_idx,
        "peak1_val": peak1_val,
        "peak2_idx": peak2_idx,
        "peak2_val": peak2_val,
        "peak_gap_idx": peak_gap_idx,
        "peak2_to_peak1_ratio": peak2_to_peak1_ratio,
    })

    keep_cols = [c for c in BASE_FEATURE_COLS if c in df.columns] + ["environment_id"]
    out = pd.concat(
        [
            df[[TARGET_CLASS_COL, TARGET_RANGE_COL] + keep_cols].reset_index(drop=True),
            engineered.reset_index(drop=True),
        ],
        axis=1,
    )

    # === PHASE 4: Two-dominant-path labels/targets ===
    # Pair label follows the PDF rule set:
    # - first path LOS (NLOS=0) => pair is LOS/NLOS
    # - first path NLOS (NLOS=1) => pair is NLOS/NLOS
    out["PATH_PAIR_CLASS"] = out[TARGET_CLASS_COL].astype(int)

    # Second-path distance target derived from first-path measured range plus
    # delay-to-second-peak converted to meters using c ~= 0.299792458 m/ns.
    out[TARGET_SECOND_RANGE_COL] = (
        out[TARGET_RANGE_COL]
        + (out["peak2_idx"] - out["FP_IDX"]) * SPEED_OF_LIGHT_M_PER_NS
    )
    
    metadata = {
        "num_cir_samples": m,
        "num_base_features": len(keep_cols),
        "num_engineered_features": len(engineered.columns),
        "total_model_features": len(out.columns) - 5,  # exclude task targets and metadata
        "note": "Includes explicit two-path outputs: PATH_PAIR_CLASS and SECOND_PATH_RANGE",
    }
    
    return out, metadata


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Generate comprehensive dataset statistics for reporting (PDF Data Analysis)."""
    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "nlos_count": int(df[TARGET_CLASS_COL].sum()),
        "los_count": int((1 - df[TARGET_CLASS_COL]).sum()),
        "nlos_ratio": float(df[TARGET_CLASS_COL].mean()),
        "range_mean_m": float(df[TARGET_RANGE_COL].mean()),
        "range_std_m": float(df[TARGET_RANGE_COL].std()),
        "range_min_m": float(df[TARGET_RANGE_COL].min()),
        "range_max_m": float(df[TARGET_RANGE_COL].max()),
        "num_missing": int(df.isna().sum().sum()),
    }
    return pd.DataFrame([summary])


def save_engineered_dataset(df: pd.DataFrame, file_path: Path = ENGINEERED_DATA_FILE) -> Path:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)
    return file_path


def load_engineered_dataset(file_path: Path = ENGINEERED_DATA_FILE) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Engineered dataset not found: {file_path}")
    return pd.read_csv(file_path)
