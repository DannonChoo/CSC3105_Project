# CSC3105 Project

Project summary report: https://www.overleaf.com/read/hbshbvrkyypj#33840b

GitHub repository: https://github.com/DannonChoo/CSC3105_Project

5 min Youtube Demo: https://www.youtube.com/watch?v=4LUbLdf90iM

## Project Overview

This project builds an end-to-end analytics pipeline for ultrawideband ranging data. It starts from the raw CSV parts under `data/`, cleans and preprocesses the channel impulse response signals, engineers interpretable features, trains predictive models, and writes plots, tables, trained models, and a metrics summary to `outputs/`.

The project addresses two connected problems:

1. Classifying whether a sample belongs to a line-of-sight or non-line-of-sight pair.
2. Estimating the dominant path range values for the first and second paths.

The main entry point is `src/main.py`.

## Dataset And Engineered Data

Raw input files:

- `data/uwb_dataset_part1.csv`
- `data/uwb_dataset_part2.csv`
- `data/uwb_dataset_part3.csv`
- `data/uwb_dataset_part4.csv`
- `data/uwb_dataset_part5.csv`
- `data/uwb_dataset_part6.csv`
- `data/uwb_dataset_part7.csv`

Feature-engineered dataset:

- `data/feature_engineered/uwb_feature_engineered_dataset.csv`

The pipeline saves the engineered dataset in that location and reuses it on later runs when available.

Dataset profile from the current pipeline run:

- 42,000 samples
- 21,000 LOS samples and 21,000 NLOS samples
- 1016 CIR taps per record (`CIR0` to `CIR1015`)
- 39 model input features after feature-space reduction

## What The Code Does

The pipeline performs the following sequence:

1. Load the raw UWB parts and clean invalid or missing values.
2. Normalize CIR values using `RXPACC`.
3. Denoise CIR waveforms with a Savitzky-Golay filter.
4. Build interpretable features from the cleaned signal.
5. Cap outliers with an IQR-based rule.
6. Generate exploratory plots and summary tables.
7. Split the data into train and test sets using a stratified 70/30 split.
8. Train and compare classification models for the pair label task.
9. Train and compare regression models for the two range targets.
10. Export the selected models, evaluation tables, feature-importance rankings, and a JSON metrics summary.

## Latest Output Metrics

Classification task:

- Target: `PATH_PAIR_CLASS` where `0 = LOS/NLOS` and `1 = NLOS/NLOS`
- Selected model: `dnn_mlp_classifier`
- Accuracy: 0.8806
- Precision: 0.9025
- Recall: 0.8533
- F1 score: 0.8772
- ROC-AUC: 0.9492
- Validation ROC-AUC: 0.9497

Regression task:

- Targets: `RANGE` and `SECOND_PATH_RANGE`
- Selected model: `dnn_mlp_regressor`
- RMSE for `RANGE`: 1.3345
- RMSE for `SECOND_PATH_RANGE`: 1.3597
- MAE for `RANGE`: 1.0111
- MAE for `SECOND_PATH_RANGE`: 1.0317
- R2 for `RANGE`: 0.6754
- R2 for `SECOND_PATH_RANGE`: 0.8114
- Average R2: 0.7434
- Validation R2: 0.7409

## Output Files

### Models

- `outputs/models/los_nlos_classifier.joblib`
- `outputs/models/range_regressor.joblib`

### Tables

- `outputs/tables/classification_metrics.csv`
- `outputs/tables/classification_model_selection.csv`
- `outputs/tables/classification_report.csv`
- `outputs/tables/dataset_summary.csv`
- `outputs/tables/feature_describe.csv`
- `outputs/tables/feature_importance_classifier.csv`
- `outputs/tables/feature_importance_regressor.csv`
- `outputs/tables/regression_metrics.csv`
- `outputs/tables/regression_model_selection.csv`

### Plots

- `outputs/plots/class_distribution.png`
- `outputs/plots/range_histogram.png`
- `outputs/plots/cir_samples_by_class.png`
- `outputs/plots/cir_preprocessing_comparison.png`
- `outputs/plots/second_dominant_path_detection.png`
- `outputs/plots/environment_wise_analysis.png`
- `outputs/plots/feature_reduction_summary.png`
- `outputs/plots/feature_correlation_heatmap.png`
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
- `outputs/plots/feature_importance_classifier.png`
- `outputs/plots/feature_importance_regressor.png`

### Summary

- `outputs/metrics_summary.json`

## How To Run

From the project root:

```bash
pip install -r requirements.txt
python src/main.py
```

On the first run, the pipeline builds the feature-engineered dataset from the raw CSV files and saves it to `data/feature_engineered/uwb_feature_engineered_dataset.csv`. Later runs reuse that file automatically when it exists.

