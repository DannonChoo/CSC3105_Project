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
