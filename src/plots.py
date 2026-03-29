from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay


def save_class_distribution(df: pd.DataFrame, path: Path) -> None:
    """Visualize class balance per PDF Data Visualization / result analysis."""
    counts = df["NLOS"].value_counts().sort_index()
    labels = ["LOS (0)", "NLOS (1)"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts.values, color=["#2ecc71", "#e74c3c"], alpha=0.8)
    ax.set_title("Class Distribution (LOS vs NLOS)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count", fontsize=12)
    ax.set_ylim(0, max(counts.values) * 1.1)
    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f"{int(height):,}", ha="center", va="bottom", fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_range_histogram(df: pd.DataFrame, path: Path) -> None:
    """Visualize measured range distribution and statistics."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["RANGE"], bins=50, color="#3498db", alpha=0.7, edgecolor="black")
    ax.axvline(df["RANGE"].mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {df['RANGE'].mean():.2f}m")
    ax.axvline(df["RANGE"].median(), color="green", linestyle="--", linewidth=2, label=f"Median: {df['RANGE'].median():.2f}m")
    ax.set_title("Measured Range Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Range (meters)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    """Visualize classification confusion matrix per PDF Data Analysis / confusion matrix."""
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["LOS", "NLOS"])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(values_format="d", ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Confusion Matrix (LOS/NLOS Classification)", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(y_true, y_score, path: Path) -> None:
    """ROC curve for binary classification evaluation per PDF Evaluation criteria."""
    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax, color="#e74c3c", linewidth=2.5)
    ax.set_title("ROC Curve (LOS/NLOS Classifier)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(imp_df: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    """Top-N feature importance bar chart per PDF feature ranking."""
    show = imp_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(show["feature"], show["importance"], color="#9b59b6", alpha=0.8)
    ax.set_title(f"Top {top_n} Feature Importances (Tree-based)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.grid(True, alpha=0.3, axis="x")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_actual_vs_predicted(y_true, y_pred, path: Path) -> None:
    """Scatter plot of actual vs predicted range for regression evaluation."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, alpha=0.4, s=20, color="#3498db")
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect prediction")
    ax.set_xlabel("Actual Range (m)", fontsize=12)
    ax.set_ylabel("Predicted Range (m)", fontsize=12)
    ax.set_title("Actual vs Predicted Range (Regression)", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_residual_plot(y_true, y_pred, path: Path) -> None:
    """Residual plot to assess regression bias and variance."""
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(y_pred, residuals, alpha=0.4, s=20, color="#16a085")
    ax.axhline(0.0, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Predicted Range (m)", fontsize=12)
    ax.set_ylabel("Residual (Actual - Predicted, m)", fontsize=12)
    ax.set_title("Residual Plot (Regression Diagnostics)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_cir_samples(df: pd.DataFrame, cir_cols: list[str], path: Path, n_samples: int = 3) -> None:
    """
    Visualize raw CIR waveforms by class per PDF Data Visualization / CIR inspection.
    
    Justification: CIR waveform shape distinguishes LOS (clean peak) from NLOS (multiple/delayed peaks).
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    for class_label, ax in enumerate(axes):
        subset = df[df["NLOS"] == class_label]
        samples_idx = subset.sample(min(n_samples, len(subset)), random_state=42).index
        
        t = np.arange(len(cir_cols))
        for idx in samples_idx:
            cir = df.loc[idx, cir_cols].to_numpy(dtype=float)
            ax.plot(t, cir, alpha=0.6, linewidth=1)
        
        class_name = "NLOS" if class_label == 1 else "LOS"
        ax.set_title(f"Sample CIR Waveforms - {class_name} Condition", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time Index (~ns)")
        ax.set_ylabel("CIR Magnitude")
        ax.grid(True, alpha=0.3)
    
    fig.suptitle("Channel Impulse Response (CIR) Inspection", fontsize=14, fontweight="bold", y=1.00)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_distributions(df: pd.DataFrame, feature_cols: list[str], path: Path, n_features: int = 9) -> None:
    """Distributions of top engineered features by class for EDA."""
    n_features = min(n_features, len(feature_cols))
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows*4))
    axes = axes.flatten()
    
    for i, col in enumerate(feature_cols[:n_features]):
        ax = axes[i]
        for class_label in [0, 1]:
            data = df[df["NLOS"] == class_label][col].dropna()
            class_name = "NLOS" if class_label == 1 else "LOS"
            ax.hist(data, bins=30, alpha=0.5, label=class_name)
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_features, len(axes)):
        axes[i].axis("off")
    
    fig.suptitle("Feature Distributions by Class", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_outlier_capping_effect(df_before: pd.DataFrame, df_after: pd.DataFrame, 
                                  cap_cols: list[str], path: Path) -> None:
    """
    Show before/after outlier capping effect per PDF Data Preparation / outlier handling.
    """
    plot_cols = cap_cols[:4]  # Show first 4 features
    n_cols = 2
    n_rows = len(plot_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows*4))
    if n_rows == 1:
        axes = np.array([axes])
    
    for i, col in enumerate(plot_cols):
        # Before
        axes[i, 0].hist(df_before[col].dropna(), bins=40, color="#e74c3c", alpha=0.7)
        axes[i, 0].set_title(f"{col} (Before Capping)", fontweight="bold")
        axes[i, 0].set_ylabel("Frequency")
        axes[i, 0].grid(True, alpha=0.3)
        
        # After
        axes[i, 1].hist(df_after[col].dropna(), bins=40, color="#2ecc71", alpha=0.7)
        axes[i, 1].set_title(f"{col} (After IQR Capping)", fontweight="bold")
        axes[i, 1].set_ylabel("Frequency")
        axes[i, 1].grid(True, alpha=0.3)
    
    fig.suptitle("Outlier Capping Effect (IQR-based)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_selection_scores(scores: dict[str, float], path: Path, title: str, metric_label: str) -> None:
    """Bar chart for model-selection validation scores."""
    names = list(scores.keys())
    values = [float(scores[k]) for k in names]
    order = np.argsort(values)
    names = [names[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, values, color="#34495e", alpha=0.85)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(metric_label)
    ax.grid(True, alpha=0.3, axis="x")
    for b, v in zip(bars, values):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.4f}", va="center", ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_nn_loss_curve(loss_curve: list[float], path: Path, title: str) -> None:
    """Training loss curve for MLP-based models."""
    if not loss_curve:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(loss_curve) + 1), loss_curve, color="#c0392b", linewidth=2)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_preprocessing_waveforms(
    raw_df: pd.DataFrame,
    normalized_df: pd.DataFrame,
    denoised_df: pd.DataFrame,
    cir_cols: list[str],
    path: Path,
    n_samples_per_class: int = 1,
) -> None:
    """Compare raw, normalized, and denoised CIR waveforms on the same samples."""
    selected_indices: list[int] = []
    for class_label in [0, 1]:
        subset_idx = raw_df[raw_df["NLOS"] == class_label].index
        if len(subset_idx) == 0:
            continue
        choose_n = min(n_samples_per_class, len(subset_idx))
        selected = raw_df.loc[subset_idx].sample(choose_n, random_state=42).index.tolist()
        selected_indices.extend(selected)

    if not selected_indices:
        return

    n_rows = len(selected_indices)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, max(4 * n_rows, 6)), sharex=True)
    if n_rows == 1:
        axes = np.array([axes])

    x = np.arange(len(cir_cols))
    stages = [
        ("Raw CIR", raw_df, "#7f8c8d"),
        ("Normalized CIR", normalized_df, "#2980b9"),
        ("Denoised CIR", denoised_df, "#16a085"),
    ]

    for row_i, idx in enumerate(selected_indices):
        class_name = "NLOS" if int(raw_df.loc[idx, "NLOS"]) == 1 else "LOS"
        for col_i, (stage_name, frame, color) in enumerate(stages):
            ax = axes[row_i, col_i]
            y = frame.loc[idx, cir_cols].to_numpy(dtype=float)
            ax.plot(x, y, color=color, linewidth=1.2)
            ax.set_title(f"{stage_name} | Sample {idx} ({class_name})", fontsize=10, fontweight="bold")
            ax.set_ylabel("CIR Magnitude")
            ax.grid(True, alpha=0.25)
            if row_i == n_rows - 1:
                ax.set_xlabel("Tap Index (~1 ns resolution)")

    fig.suptitle("CIR Preprocessing Comparison: Raw vs Normalized vs Denoised", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_second_path_detection(
    df: pd.DataFrame,
    cir_cols: list[str],
    path: Path,
    n_samples: int = 6,
) -> None:
    """Visualize first and second dominant path detection on denoised CIR samples."""
    required_cols = {"NLOS", "FP_IDX", "sp_found", "sp_idx"}
    if not required_cols.issubset(df.columns):
        return

    if df.empty:
        return

    sample_count = min(n_samples, len(df))
    sample_df = df.sample(sample_count, random_state=42)

    n_cols = 2
    n_rows = int(np.ceil(sample_count / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, max(4 * n_rows, 4)), sharex=True)
    axes = np.array(axes).reshape(-1)

    x = np.arange(len(cir_cols))
    for i, (_, row) in enumerate(sample_df.iterrows()):
        ax = axes[i]
        y = row[cir_cols].to_numpy(dtype=float)
        fp_idx = int(np.clip(row["FP_IDX"], 0, len(cir_cols) - 1))
        class_name = "NLOS" if int(row["NLOS"]) == 1 else "LOS"

        ax.plot(x, y, color="#2c3e50", linewidth=1.2, label="Denoised CIR")
        ax.axvline(fp_idx, color="#27ae60", linestyle="--", linewidth=1.5, label="First path (FP_IDX)")

        if int(row.get("sp_found", 0)) == 1 and pd.notna(row.get("sp_idx")):
            sp_idx = int(np.clip(row["sp_idx"], 0, len(cir_cols) - 1))
            ax.axvline(sp_idx, color="#e74c3c", linestyle="--", linewidth=1.5, label="Second dominant path")
            ax.scatter([sp_idx], [y[sp_idx]], color="#e74c3c", s=25, zorder=3)

        ax.set_title(f"Sample {int(row.name)} ({class_name})", fontsize=10, fontweight="bold")
        ax.set_ylabel("CIR Magnitude")
        ax.grid(True, alpha=0.25)
        if i >= (n_rows - 1) * n_cols:
            ax.set_xlabel("Tap Index (~1 ns resolution)")

    for j in range(sample_count, len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Second Dominant Path Detection on CIR", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_reduction_summary(
    raw_num_features: int,
    engineered_total_features: int,
    model_input_features: int,
    path: Path,
) -> None:
    """Show feature-space reduction from raw dataset to model-ready inputs."""
    labels = ["Raw input columns", "Engineered table columns", "Model input features"]
    values = [raw_num_features, engineered_total_features, model_input_features]
    colors = ["#95a5a6", "#3498db", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color=colors, alpha=0.85)
    ax.set_title("Feature-Space Reduction Summary", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Columns / Features")
    ax.grid(True, alpha=0.25, axis="y")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value)}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    if raw_num_features > 0:
        reduction_pct = 100.0 * (1.0 - (model_input_features / raw_num_features))
        ax.text(
            0.02,
            0.95,
            f"Reduction raw -> model: {reduction_pct:.1f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_environment_analysis(df: pd.DataFrame, path: Path) -> None:
    """Visualize class behavior and range trends across indoor environments."""
    if "environment_id" not in df.columns:
        return

    env_counts = (
        df.groupby(["environment_id", "NLOS"]).size().unstack(fill_value=0).sort_index()
    )
    if 0 not in env_counts.columns:
        env_counts[0] = 0
    if 1 not in env_counts.columns:
        env_counts[1] = 0
    env_counts = env_counts[[0, 1]]

    env_stats = (
        df.groupby("environment_id")["RANGE"]
        .agg(["mean", "median", "std"])
        .fillna(0.0)
        .sort_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    env_labels = env_counts.index.astype(int).astype(str)
    axes[0].bar(env_labels, env_counts[0].values, label="LOS", color="#2ecc71", alpha=0.85)
    axes[0].bar(
        env_labels,
        env_counts[1].values,
        bottom=env_counts[0].values,
        label="NLOS",
        color="#e74c3c",
        alpha=0.85,
    )
    axes[0].set_title("Class Distribution by Environment", fontweight="bold")
    axes[0].set_xlabel("Environment ID")
    axes[0].set_ylabel("Sample Count")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25, axis="y")

    x_idx = np.arange(len(env_labels))
    axes[1].plot(x_idx, env_stats["mean"].values, marker="o", linewidth=2, label="Mean range")
    axes[1].plot(x_idx, env_stats["median"].values, marker="s", linewidth=2, label="Median range")
    axes[1].fill_between(
        x_idx,
        (env_stats["mean"] - env_stats["std"]).values,
        (env_stats["mean"] + env_stats["std"]).values,
        alpha=0.2,
        color="#3498db",
        label="Mean ± std",
    )
    axes[1].set_title("Range Trend by Environment", fontweight="bold")
    axes[1].set_xlabel("Environment ID")
    axes[1].set_ylabel("Range (m)")
    axes[1].set_xticks(np.arange(len(env_labels)))
    axes[1].set_xticklabels(env_labels)
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Environment-Wise UWB Behavior Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_correlation_heatmap(
    df: pd.DataFrame,
    path: Path,
    max_features: int = 20,
) -> None:
    """Plot a correlation heatmap for the highest-variance numeric model features."""
    numeric = df.select_dtypes(include=[np.number]).copy()
    exclude_cols = {"NLOS", "PATH_PAIR_CLASS", "RANGE", "SECOND_PATH_RANGE", "environment_id"}
    keep_cols = [c for c in numeric.columns if c not in exclude_cols]
    if not keep_cols:
        return

    variances = numeric[keep_cols].var().sort_values(ascending=False)
    corr_cols = variances.head(max_features).index.tolist()
    corr = numeric[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_cols)))
    ax.set_yticks(np.arange(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=90, fontsize=8)
    ax.set_yticklabels(corr_cols, fontsize=8)
    ax.set_title(
        f"Feature Correlation Heatmap (Top {len(corr_cols)} by Variance)",
        fontsize=13,
        fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation", rotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
