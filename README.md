# CSC3105 Mini Project Report Guide

## 1. Project Scope

This repository implements an end-to-end data analytics pipeline for the UWB LOS/NLOS coursework context in `CSC3105_Mini_Project_2026.pdf`.

The implemented objectives are:
1. Pair-wise dominant-path classification using `PATH_PAIR_CLASS`.
2. Two-target dominant-path distance estimation using `RANGE` and `SECOND_PATH_RANGE`.
3. Full 3D analytics workflow: data preparation, data mining, data visualization, and result analysis.

## 2. Dataset Context

Input files:
- `uwb_dataset_part1.csv` to `uwb_dataset_part7.csv`

Observed dataset profile:
- 42,000 samples
- 21,000 LOS and 21,000 NLOS samples
- 1016 CIR taps (`CIR0` to `CIR1015`) and core tabular UWB features

The pipeline attaches `environment_id` and `source_file` metadata for traceability.

## 3. Current Implementation Summary

Main execution entry point:
- `src/main.py`

Pipeline phases:
1. Load and clean
2. CIR preprocessing
3. Feature engineering and outlier handling
4. Exploratory data analysis and plotting
5. Validation and split
6. Pair-class classification model selection and evaluation
7. Two-target regression model selection and evaluation
8. Feature importance ranking
9. Metrics summary export

## 4. PDF Question Responses

### a. Data Preparation and Preprocessing

#### I. Need for data reduction
Decision: Yes.

Reasoning:
- Directly training on all 1016 CIR taps can increase noise sensitivity and model complexity.
- The implementation creates compact engineered features that preserve discriminative signal behavior.

#### II. Need for feature extraction or transformation
Decision: Yes.

Implemented transformations:
- CIR normalization using `RXPACC`.
- Savitzky-Golay denoising.
- Peak, lag, energy, and local-window CIR features.
- IQR-based outlier capping.

#### III. Need for class labeling for two-path tasks
Decision: Yes, derived labels are required for pair-level formulation.

Implemented labels/targets:
- `PATH_PAIR_CLASS`: pair classification target.
  - `0` represents LOS/NLOS pair.
  - `1` represents NLOS/NLOS pair.
- `RANGE` and `SECOND_PATH_RANGE`: two regression targets.

#### IV. Need for data cleaning
Decision: Yes.

Implemented cleaning:
- Numeric coercion.
- Null handling with median imputation.
- Duplicate removal.
- Class label integrity checks.
- Pre-training finite-value validation.

#### V. Feature importance ranking
Decision: Yes.

Implementation:
- Native tree-based importance when available.
- Permutation importance fallback for models without native importances (for example DNN models).

Current top features are exported to:
- `outputs/tables/feature_importance_classifier.csv`
- `outputs/tables/feature_importance_regressor.csv`

#### VI. Need for synthetic data
Decision: Not required for the baseline submission.

Reasoning:
- Current dataset size and class balance are sufficient for baseline robustness checks.
- Synthetic augmentation remains future work, subject to physical validity constraints.

### b. Data Mining

#### I. Supervised or unsupervised and preferred algorithms
Decision: Supervised learning.

Reasoning:
- Labeled targets exist for classification and regression tasks.

Implemented model candidates:
- Classification: ExtraTrees, DNN MLP.
- Regression: RandomForest variants, ExtraTrees, DNN MLP, RF/ET blend.

Selection policy:
- Classification: maximize validation ROC-AUC.
- Regression: maximize validation average R2 across both regression targets.

#### II. Split ratio decision
Current setting:
- `70:30` train/test split (`TEST_SIZE = 0.3` in `src/config.py`).

Methodology:
- Stratified splitting for pair classification target.

#### III. Performance metrics
Implemented metrics:
- Classification: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, ROC curve.
- Regression: RMSE, MAE, and R2 for each target (`RANGE`, `SECOND_PATH_RANGE`) and averages.
- Model selection score tables for both tasks.

Latest run outputs:
- Classification selected model: `dnn_mlp_classifier`
- Regression selected model: `dnn_mlp_regressor`

Latest regression metrics:
- RMSE (`RANGE`): 1.3345
- RMSE (`SECOND_PATH_RANGE`): 1.3597
- MAE (`RANGE`): 1.0111
- MAE (`SECOND_PATH_RANGE`): 1.0317
- R2 (`RANGE`): 0.6754
- R2 (`SECOND_PATH_RANGE`): 0.8114
- Average R2: 0.7434

### c. Data Visualization

Implemented plots include:
- Class distribution histogram.
- Range histogram.
- CIR samples by class.
- Feature distribution grid.
- Outlier capping before/after comparison.
- Confusion matrix.
- ROC curve.
- Regression actual-vs-predicted plots for both targets.
- Regression residual plots for both targets.
- Model-selection score bar charts.
- DNN training loss curves when selected.

### d. Result Analysis

Theoretical justification:
- LOS/NLOS behavior is strongly linked to peak structure and energy distribution in CIR.
- RXPACC normalization and denoising improve comparability and robustness.
- Pair-class framing aligns with the PDF rule about two dominant shortest paths.
- Two-target regression aligns with the PDF requirement to estimate distances for both dominant paths.
- Validation-driven model selection reduces arbitrary model choice and supports defensible reporting.

## 5. Output Artifacts

### Models
- `outputs/models/los_nlos_classifier.joblib`
- `outputs/models/range_regressor.joblib`

### Tables
- `outputs/tables/classification_metrics.csv`
- `outputs/tables/regression_metrics.csv`
- `outputs/tables/classification_model_selection.csv`
- `outputs/tables/regression_model_selection.csv`
- `outputs/tables/classification_report.csv`
- `outputs/tables/dataset_summary.csv`
- `outputs/tables/feature_describe.csv`
- `outputs/tables/feature_importance_classifier.csv`
- `outputs/tables/feature_importance_regressor.csv`

### Plots
- `outputs/plots/class_distribution.png`
- `outputs/plots/range_histogram.png`
- `outputs/plots/cir_samples_by_class.png`
- `outputs/plots/feature_distributions.png`
- `outputs/plots/outlier_capping_effect.png`
- `outputs/plots/confusion_matrix.png`
- `outputs/plots/roc_curve.png`
- `outputs/plots/actual_vs_predicted_range.png`
- `outputs/plots/residual_plot_range.png`
- `outputs/plots/actual_vs_predicted_second_path_range.png`
- `outputs/plots/residual_plot_second_path_range.png`
- `outputs/plots/classification_model_selection.png`
- `outputs/plots/regression_model_selection.png`
- `outputs/plots/dnn_classification_loss_curve.png`
- `outputs/plots/dnn_regression_loss_curve.png`

### Summary
- `outputs/metrics_summary.json`

## 6. Reproducible Run Steps

```bash
pip install -r requirements.txt
python src/main.py
```

## 7. Formal Conclusion

The codebase now implements the two dominant-path distance estimation task as a supervised multi-target regression problem with explicit targets. The pair-class classification objective is also formalized through `PATH_PAIR_CLASS`. The implementation addresses the stated PDF checklist items with generated metrics, plots, and feature-importance rankings suitable for report inclusion.

## 8. Regression Hint Interpretation and Implementation

PDF hint:
- "Use FP_IDX and measured range to correlate to next second dominant path if possible"

Implemented interpretation:
- `SECOND_PATH_RANGE` is constructed as a second-path distance target:

```python
SECOND_PATH_RANGE = RANGE + (peak2_idx - FP_IDX) * 0.299792458
```

Technical rationale:
- `peak2_idx - FP_IDX` approximates additional path delay in nanoseconds.
- Multiplying by `0.299792458 m/ns` converts delay into extra propagation distance.
- Adding this to `RANGE` forms a defensible second-path distance proxy for two-target regression.

Why old regression reached very high `R2` (about `0.99`):
- In the old pipeline, `second_path_range_est_m` was created from `RANGE` and retained as an input feature for the model that predicts `RANGE`.
- This creates target leakage because the model receives a direct transformation of the target in `X`.
- Old feature importance confirms this: `second_path_range_est_m` dominated the regressor importance ranking.

Leakage validation for the current implementation:
- In the current pipeline, `SECOND_PATH_RANGE` is treated as a regression target, not a model input feature.
- Regression inputs explicitly exclude both `RANGE` and `SECOND_PATH_RANGE`.
- Therefore, there is no train/test feature leakage for the current regression tasks.

Limitation to report clearly:
- `SECOND_PATH_RANGE` depends on `RANGE` by construction and is not an independently measured second-path ground truth.
- This is a target-definition dependency, not feature leakage, and should be documented as a methodological assumption.

## 9. Additional Output Metric Validation

The generated outputs were validated with additional consistency and plausibility checks.

Classification checks:
- Dataset class balance is exactly `0.5` (`21000` LOS and `21000` NLOS).
- Test accuracy is `0.8806`, which is substantially above random baseline `0.5`.
- ROC-AUC is `0.9492`, indicating strong ranking performance.
- Per-class recall remains reasonably balanced (`0.9078` for class `0`, `0.8533` for class `1`).

Regression checks:
- Reported aggregate metrics are internally consistent:
  - `r2_avg = (r2_range + r2_second_path) / 2`
  - `rmse_avg = (rmse_range + rmse_second_path) / 2`
  - `mae_avg = (mae_range + mae_second_path) / 2`
- `RMSE_RANGE / RANGE_STD = 1.3345 / 2.3560 = 0.5664`, which is plausible for noisy indoor UWB regression.
- `R2_RANGE = 0.6754` and `R2_SECOND_PATH = 0.8114` are materially below unrealistically inflated values such as `0.99`, consistent with leakage-safe modeling.

Second-target plausibility diagnostics:
- `SECOND_PATH_RANGE` has very few negatives (`6` out of `42000`, ratio `0.000143`).
- `SECOND_PATH_RANGE < RANGE` occurs in about `1.60%` of samples, which reflects occasional peak-index ordering artifacts.
- These diagnostics are acceptable for baseline work but should be documented in the report as a known data-construction limitation.

Conclusion on metric sense relative to PDF context:
- The current metrics are coherent, internally consistent, and aligned with the PDF emphasis on defensible 3D analytics methodology rather than maximizing raw accuracy alone.