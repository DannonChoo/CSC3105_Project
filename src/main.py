
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import (
    OUTPUT_DIR, MODEL_DIR, PLOT_DIR, TABLE_DIR, TEST_SIZE, TARGET_RANGE_COL,
    TARGET_SECOND_RANGE_COL, TARGET_CLASS_COL, ENGINEERED_DATA_FILE, USE_SAVED_ENGINEERED_DATASET,
    PLOT_CIR_SAMPLES, PLOT_OUTLIER_ANALYSIS, PLOT_SECOND_PATH,
)
from data_utils import (
    load_all_parts, clean_dataset, normalize_cir, denoise_cir, 
    apply_outlier_capping, extract_second_path_exploratory, add_interpretable_cir_features,
    build_feature_table, get_cir_columns, summarize_dataset,
    save_engineered_dataset, load_engineered_dataset,
)
from modeling import (
    validate_modeling_data,
    split_data,
    train_classifier,
    train_regressor,
    feature_importance_from_pipeline,
    save_model,
)
from plots import (
    save_class_distribution, save_range_histogram, save_confusion_matrix,
    save_roc_curve, save_feature_importance, save_actual_vs_predicted,
    save_residual_plot, save_cir_samples, save_feature_distributions,
    save_outlier_capping_effect,
    save_model_selection_scores,
    save_nn_loss_curve,
    save_preprocessing_waveforms,
    save_second_path_detection,
    save_feature_reduction_summary,
    save_environment_analysis,
    save_feature_correlation_heatmap,
)


def main() -> None:
    """
    End-to-end data analytics pipeline aligning with PDF requirements.
    
    Implementation covers:
    1. Data preparation (cleaning, preprocessing, feature extraction)
    2. Data mining (supervised learning with rigorous train/test split)
    3. Data visualization (comprehensive EDA and result plots)
    4. Result analysis (metrics, feature importance, interpretability)
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DATA ANALYTICS PIPELINE - UWB LOS/NLOS Classification & Range Estimation")
    print("=" * 80)

    if USE_SAVED_ENGINEERED_DATASET and ENGINEERED_DATA_FILE.exists():
        print("\n[PHASE 1-3] Loading feature-engineered dataset...")
        features = load_engineered_dataset(ENGINEERED_DATA_FILE)
        print(f"[OK] Loaded engineered dataset: {features.shape[0]:,} samples x {features.shape[1]} columns")

        raw = load_all_parts()
        clean = clean_dataset(raw)
        cir_cols = get_cir_columns(clean)
        clean_normalized = normalize_cir(clean, cir_cols)
        clean_denoised = denoise_cir(clean_normalized, cir_cols)
    else:
        # ========================================================================
        # PHASE 1: LOAD & INITIAL CLEANING (PDF Data Preparation / Data Cleaning)
        # ========================================================================
        print("\n[PHASE 1] Loading and cleaning dataset...")
        raw = load_all_parts()
        print(f"[OK] Loaded {raw.shape[0]:,} samples x {raw.shape[1]} columns")

        clean = clean_dataset(raw)
        print(f"[OK] After cleaning: {clean.shape[0]:,} samples")

        # ========================================================================
        # PHASE 2: CIR PREPROCESSING (PDF Data Preparation / Data Preprocessing)
        # ========================================================================
        print("\n[PHASE 2] CIR preprocessing (normalization & denoising)...")
        cir_cols = get_cir_columns(clean)
        print(f"  Found {len(cir_cols)} CIR samples per record")

        # CIR Normalization: per PDF context requires handling receiver sensitivity variations
        clean_normalized = normalize_cir(clean, cir_cols)
        print("[OK] CIR normalized by RXPACC (receiver preamble count)")

        # CIR Denoising: per PDF context for robust multipath detection
        clean_denoised = denoise_cir(clean_normalized, cir_cols)
        print("[OK] CIR denoised with Savitzky-Golay filter")

        # ========================================================================
        # PHASE 3: FEATURE ENGINEERING (PDF Data Preparation / feature extraction)
        # ========================================================================
        print("\n[PHASE 3] Feature engineering and outlier analysis...")

        # Add interpretable CIR-derived features
        clean_engineered = add_interpretable_cir_features(clean_denoised, cir_cols)
        print("[OK] Added CIR summary statistics, energy windows, peak ratios")

        # Build comprehensive feature table (includes second-path for analysis only)
        features, feat_metadata = build_feature_table(clean_engineered)
        print(f"[OK] Built feature table: {feat_metadata['num_base_features']} base + "
              f"{feat_metadata['num_engineered_features']} engineered features")
        print(f"  → {feat_metadata['note']}")

        saved_path = save_engineered_dataset(features, ENGINEERED_DATA_FILE)
        print(f"[OK] Saved feature-engineered dataset to {saved_path}")

    # Outlier capping per PDF context (data cleaning robustness)
    features_capped, outlier_bounds = apply_outlier_capping(features)
    print(f"[OK] Applied IQR-based outlier capping ({len(outlier_bounds)} features)")

    # ========================================================================
    # PHASE 4: EXPLORATORY DATA ANALYSIS (PDF Data Visualization)
    # ========================================================================
    print("\n[PHASE 4] Exploratory data analysis and documentation...")

    # Dataset summary statistics
    summary = summarize_dataset(clean)
    summary.to_csv(TABLE_DIR / "dataset_summary.csv", index=False)
    print(f"[OK] Dataset summary: {summary['rows'].values[0]:,} total samples")
    print(f"  LOS: {summary['los_count'].values[0]:,} | NLOS: {summary['nlos_count'].values[0]:,}")

    # Feature statistics (before outlier capping)
    features_describe = features.describe().T
    features_describe.to_csv(TABLE_DIR / "feature_describe.csv")
    print("[OK] Feature descriptive statistics saved")

    # Class distribution and range statistics
    print("\n  Creating visualization plots...")
    save_class_distribution(clean, PLOT_DIR / "class_distribution.png")
    print("    [OK] Class distribution histogram")

    save_range_histogram(clean, PLOT_DIR / "range_histogram.png")
    print("    [OK] Range distribution histogram")

    save_environment_analysis(clean, PLOT_DIR / "environment_wise_analysis.png")
    print("    [OK] Environment-wise class/range analysis")

    # CIR waveform samples (key discriminant per PDF context)
    if PLOT_CIR_SAMPLES:
        save_cir_samples(clean_denoised, cir_cols, PLOT_DIR / "cir_samples_by_class.png", n_samples=3)
        print("    [OK] CIR waveforms visualization (LOS vs NLOS)")

        save_preprocessing_waveforms(
            clean,
            clean_normalized,
            clean_denoised,
            cir_cols,
            PLOT_DIR / "cir_preprocessing_comparison.png",
            n_samples_per_class=1,
        )
        print("    [OK] Raw vs normalized vs denoised CIR comparison")

    if PLOT_SECOND_PATH:
        vis_samples = clean_denoised[[TARGET_CLASS_COL, "FP_IDX", "STDEV_NOISE", "RXPACC", *cir_cols]].copy()
        per_class_samples = []
        for class_label in [0, 1]:
            subset = vis_samples[vis_samples[TARGET_CLASS_COL] == class_label]
            if subset.empty:
                continue
            per_class_samples.append(subset.sample(min(6, len(subset)), random_state=42))
        vis_samples = pd.concat(per_class_samples, axis=0).reset_index(drop=True)
        sp_info = vis_samples.apply(lambda row: extract_second_path_exploratory(row, cir_cols), axis=1)
        vis_second_path = pd.concat([vis_samples, sp_info], axis=1)
        save_second_path_detection(
            vis_second_path,
            cir_cols,
            PLOT_DIR / "second_dominant_path_detection.png",
            n_samples=min(12, len(vis_second_path)),
        )
        print("    [OK] Second dominant path detection visualization")

    # Feature distributions by class
    top_features = [
        "cir_energy", "peak2_to_peak1_ratio", "cir_std",
        "post_pre_energy_ratio", "pre_fp_max", "fp_signal_value",
        "peak_gap_idx", "local_fp_max", "cir_abs_sum",
    ]
    save_feature_distributions(features_capped, top_features, PLOT_DIR / "feature_distributions.png")
    print("    [OK] Feature distributions by class")

    # Outlier capping effect (before/after)
    cap_cols = ["cir_energy", "peak1_val", "post_pre_energy_ratio", "pre_fp_max"]
    if PLOT_OUTLIER_ANALYSIS:
        save_outlier_capping_effect(features, features_capped, cap_cols, PLOT_DIR / "outlier_capping_effect.png")
        print("    [OK] Outlier capping before/after")

    save_feature_correlation_heatmap(features_capped, PLOT_DIR / "feature_correlation_heatmap.png", max_features=20)
    print("    [OK] Feature correlation heatmap")

    # ========================================================================
    # PHASE 5: DATA SPLITTING (PDF Data Mining / test accuracy methodology)
    # ========================================================================
    train_pct = int(round((1.0 - TEST_SIZE) * 100))
    test_pct = int(round(TEST_SIZE * 100))
    print(f"\n[PHASE 5] Train/test splitting (stratified {train_pct}/{test_pct})...")
    validation_info = validate_modeling_data(features_capped)
    print(f"[OK] Data validation passed: {validation_info['num_samples']:,} rows, "
          f"{validation_info['num_model_features']} model features, no missing/non-finite values")

    save_feature_reduction_summary(
        raw_num_features=clean.shape[1],
        engineered_total_features=features.shape[1],
        model_input_features=validation_info["num_model_features"],
        path=PLOT_DIR / "feature_reduction_summary.png",
    )
    print("[OK] Feature-space reduction summary")

    bundle = split_data(features_capped)
    print(f"[OK] Train set: {bundle.X_train.shape[0]:,} samples, {bundle.X_train.shape[1]} features")
    print(f"[OK] Test set: {bundle.X_test.shape[0]:,} samples")
    print(f"  Train class balance: LOS={int((1-bundle.y_cls_train).sum()):,}, "
          f"NLOS={int(bundle.y_cls_train.sum()):,}")

    # ========================================================================
    # PHASE 6: CLASSIFICATION (PDF Data Mining / LOS/NLOS prediction)
    # ========================================================================
    print("\n[PHASE 6] LOS/NLOS Binary Classification...")
    clf_model, clf_pred, clf_proba, clf_metrics, cm, clf_report, clf_val_scores, clf_nn_loss = train_classifier(bundle)
    
    print(f"[OK] Classification Results ({clf_metrics['selected_model']}):")
    print(f"    Accuracy:  {clf_metrics['accuracy']:.4f}")
    print(f"    Precision: {clf_metrics['precision']:.4f}")
    print(f"    Recall:    {clf_metrics['recall']:.4f}")
    print(f"    F1-Score:  {clf_metrics['f1']:.4f}")
    print(f"    ROC-AUC:   {clf_metrics['roc_auc']:.4f}")
    print(f"    Validation ROC-AUC (selection): {clf_metrics['validation_roc_auc']:.4f}")

    # Save classification artifacts
    clf_report.to_csv(TABLE_DIR / "classification_report.csv")
    pd.DataFrame([clf_metrics]).to_csv(TABLE_DIR / "classification_metrics.csv", index=False)
    save_model(clf_model, MODEL_DIR / "los_nlos_classifier.joblib")
    print("[OK] Model and reports saved")

    # Classification visualizations
    save_confusion_matrix(cm, PLOT_DIR / "confusion_matrix.png")
    save_roc_curve(bundle.y_cls_test, clf_proba, PLOT_DIR / "roc_curve.png")
    print("[OK] Confusion matrix and ROC curve saved")

    # Model-selection diagnostics for classification
    pd.DataFrame(
        [{"model": k, "validation_roc_auc": v} for k, v in clf_val_scores.items()]
    ).sort_values("validation_roc_auc", ascending=False).to_csv(
        TABLE_DIR / "classification_model_selection.csv", index=False
    )
    save_model_selection_scores(
        clf_val_scores,
        PLOT_DIR / "classification_model_selection.png",
        title="Classification Model Selection (Validation ROC-AUC)",
        metric_label="Validation ROC-AUC",
    )
    if clf_nn_loss:
        save_nn_loss_curve(
            clf_nn_loss,
            PLOT_DIR / "dnn_classification_loss_curve.png",
            title="DNN Classification Training Loss Curve",
        )

    # ========================================================================
    # PHASE 7: REGRESSION (PDF Data Mining / range estimation)
    # ========================================================================
    print("\n[PHASE 7] Range Estimation Regression...")
    reg_model, reg_pred, reg_metrics, reg_val_scores, reg_nn_loss = train_regressor(bundle)
    
    print(f"[OK] Regression Results ({reg_metrics['selected_model']}):")
    print(f"    RMSE (range):       {reg_metrics['rmse_range']:.4f} m")
    print(f"    RMSE (second path): {reg_metrics['rmse_second_path']:.4f} m")
    print(f"    MAE (range):        {reg_metrics['mae_range']:.4f} m")
    print(f"    MAE (second path):  {reg_metrics['mae_second_path']:.4f} m")
    print(f"    R² (range):         {reg_metrics['r2_range']:.4f}")
    print(f"    R² (second path):   {reg_metrics['r2_second_path']:.4f}")
    print(f"    Average R²:         {reg_metrics['r2_avg']:.4f}")
    print(f"    Validation R² (model selection): {reg_metrics['validation_r2']:.4f}")

    # Save regression artifacts
    pd.DataFrame([reg_metrics]).to_csv(TABLE_DIR / "regression_metrics.csv", index=False)
    save_model(reg_model, MODEL_DIR / "range_regressor.joblib")
    print("[OK] Model and reports saved")

    # Regression visualizations
    # Plot both dominant-path regression targets separately for interpretability.
    save_actual_vs_predicted(
        bundle.y_reg_test[TARGET_RANGE_COL],
        reg_pred[:, 0],
        PLOT_DIR / "actual_vs_predicted_range.png",
    )
    save_residual_plot(
        bundle.y_reg_test[TARGET_RANGE_COL],
        reg_pred[:, 0],
        PLOT_DIR / "residual_plot_range.png",
    )
    save_actual_vs_predicted(
        bundle.y_reg_test[TARGET_SECOND_RANGE_COL],
        reg_pred[:, 1],
        PLOT_DIR / "actual_vs_predicted_second_path_range.png",
    )
    save_residual_plot(
        bundle.y_reg_test[TARGET_SECOND_RANGE_COL],
        reg_pred[:, 1],
        PLOT_DIR / "residual_plot_second_path_range.png",
    )
    print("[OK] Regression plots saved")

    # Model-selection diagnostics for regression
    pd.DataFrame(
        [{"model": k, "validation_r2": v} for k, v in reg_val_scores.items()]
    ).sort_values("validation_r2", ascending=False).to_csv(
        TABLE_DIR / "regression_model_selection.csv", index=False
    )
    save_model_selection_scores(
        reg_val_scores,
        PLOT_DIR / "regression_model_selection.png",
        title="Regression Model Selection (Validation R2)",
        metric_label="Validation R2",
    )
    if reg_nn_loss:
        save_nn_loss_curve(
            reg_nn_loss,
            PLOT_DIR / "dnn_regression_loss_curve.png",
            title="DNN Regression Training Loss Curve",
        )

    # ========================================================================
    # PHASE 8: FEATURE IMPORTANCE (PDF feature importance ranking)
    # ========================================================================
    print("\n[PHASE 8] Feature importance analysis...")
    feature_names = bundle.X_train.columns.tolist()

    # Classification feature importance
    imp_df = feature_importance_from_pipeline(
        clf_model,
        feature_names,
        X_eval=bundle.X_test,
        y_eval=bundle.y_cls_test,
        task="classification",
    )
    imp_df.to_csv(TABLE_DIR / "feature_importance_classifier.csv", index=False)
    if imp_df.empty:
        print("[OK] Classification model does not expose tree-style feature_importances_.")
    else:
        save_feature_importance(imp_df, PLOT_DIR / "feature_importance_classifier.png", top_n=20)
        print(f"[OK] Top 5 classification features:")
        for idx, row in imp_df.head(5).iterrows():
            print(f"     {idx+1}. {row['feature']:30s} = {row['importance']:.4f}")

    # Regression feature importance
    imp_reg_df = feature_importance_from_pipeline(
        reg_model,
        feature_names,
        X_eval=bundle.X_test,
        y_eval=bundle.y_reg_test,
        task="regression",
    )
    imp_reg_df.to_csv(TABLE_DIR / "feature_importance_regressor.csv", index=False)
    if imp_reg_df.empty:
        print("[OK] Regression model does not expose tree-style feature_importances_.")
    else:
        save_feature_importance(imp_reg_df, PLOT_DIR / "feature_importance_regressor.png", top_n=20)
        print(f"[OK] Top 5 regression features:")
        for idx, row in imp_reg_df.head(5).iterrows():
            print(f"     {idx+1}. {row['feature']:30s} = {row['importance']:.4f}")

    # ========================================================================
    # PHASE 9: SUMMARY & REPORTING (PDF Result Analysis)
    # ========================================================================
    print("\n[PHASE 9] Final summary and metadata...")

    metrics_summary = {
        "classification": clf_metrics,
        "regression": reg_metrics,
        "data_preparation": {
            "initial_samples": int(raw.shape[0]),
            "after_cleaning": int(clean.shape[0]),
            "cir_normalization": "RXPACC-based (receiver sensitivity correction)",
            "denoising": "Savitzky-Goyal filter (window=11, polyorder=3)",
            "outlier_handling": f"IQR-based capping (k={1.5})",
            "num_features": bundle.X_train.shape[1],
        },
        "model_parameters": {
            "train_test_split": (
                f"{int(bundle.X_train.shape[0])}/{int(bundle.X_test.shape[0])} "
                f"({train_pct}/{test_pct} stratified)"
            ),
            "classification_algorithm": clf_metrics["selected_model"],
            "classification_validation_roc_auc": clf_metrics["validation_roc_auc"],
            "regression_algorithm": reg_metrics["selected_model"],
            "regression_validation_r2": reg_metrics["validation_r2"],
        },
        "data_validation": validation_info,
        "notes": {
            "two_path_targets": (
                "PATH_PAIR_CLASS is used for pair-wise LOS/NLOS classification; "
                "RANGE and SECOND_PATH_RANGE are used for multi-target regression"
            ),
            "environment_id": "Geographic context marker; kept for analysis transparency",
            "preprocessing_justification": (
                "Per PDF Data Preparation: CIR normalization corrects for hardware sensitivity variations; "
                "denoising preserves peak structure for multipath discrimination; "
                "outlier capping reduces noise impact on tree-based learners"
            ),
        },
    }

    with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print("[OK] Metrics summary saved to metrics_summary.json")

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"All outputs saved to: {OUTPUT_DIR.resolve()}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
