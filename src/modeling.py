
"""Model training, validation, selection, and serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

from config import (
    RANDOM_STATE,
    TEST_SIZE,
    TARGET_CLASS_COL,
    TARGET_RANGE_COL,
    TARGET_SECOND_RANGE_COL,
)


@dataclass
class TrainBundle:
    """Container for train/test splits used by classifier and regressor pipelines."""
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_cls_train: pd.Series
    y_cls_test: pd.Series
    y_reg_train: pd.DataFrame
    y_reg_test: pd.DataFrame


def validate_modeling_data(features: pd.DataFrame) -> dict:
    """Validate feature-table schema and numeric integrity before splitting."""
    required_cols = [
        TARGET_CLASS_COL,
        "PATH_PAIR_CLASS",
        TARGET_RANGE_COL,
        TARGET_SECOND_RANGE_COL,
    ]
    missing_required = [c for c in required_cols if c not in features.columns]
    if missing_required:
        raise ValueError(f"Data validation failed: missing required columns {missing_required}.")

    exclude_cols = [
        TARGET_CLASS_COL,
        "PATH_PAIR_CLASS",
        TARGET_RANGE_COL,
        TARGET_SECOND_RANGE_COL,
        "environment_id",
        "source_file",
    ]
    x_cols = [c for c in features.columns if c not in exclude_cols]
    x = features[x_cols]
    y_cls = features["PATH_PAIR_CLASS"]
    y_reg = features[[TARGET_RANGE_COL, TARGET_SECOND_RANGE_COL]]

    missing_x = int(x.isna().sum().sum())
    missing_y_cls = int(y_cls.isna().sum())
    missing_y_reg = int(y_reg.isna().sum().sum())
    finite_x = int(np.isfinite(x.to_numpy(dtype=float)).sum())
    total_x = int(x.shape[0] * x.shape[1])
    cls_values = sorted(y_cls.unique().tolist())

    checks = {
        "num_samples": int(len(features)),
        "num_model_features": int(x.shape[1]),
        "missing_x": missing_x,
        "missing_y_cls": missing_y_cls,
        "missing_y_reg": missing_y_reg,
        "non_finite_x": int(total_x - finite_x),
        "cls_values": cls_values,
        "regression_targets": [TARGET_RANGE_COL, TARGET_SECOND_RANGE_COL],
    }

    if missing_x > 0 or missing_y_cls > 0 or missing_y_reg > 0:
        raise ValueError("Data validation failed: missing values present after preprocessing.")
    if checks["non_finite_x"] > 0:
        raise ValueError("Data validation failed: non-finite values present in model features.")
    if set(cls_values) != {0, 1}:
        raise ValueError(f"Data validation failed: expected class labels {{0,1}}, got {cls_values}.")

    return checks


def split_data(features: pd.DataFrame) -> TrainBundle:
    """
    Split features into train/test sets for classification and regression tasks.

    Classification target: PATH_PAIR_CLASS.
    Regression targets: RANGE and SECOND_PATH_RANGE.
    """
    # Columns to exclude from model inputs: targets and metadata.
    exclude_cols = [
        TARGET_CLASS_COL,
        "PATH_PAIR_CLASS",
        TARGET_RANGE_COL,
        TARGET_SECOND_RANGE_COL,
        "environment_id", "source_file",  # Metadata, not model inputs
    ]
    X = features.drop(columns=[c for c in exclude_cols if c in features.columns])
    y_cls = features["PATH_PAIR_CLASS"].astype(int)
    y_reg = features[[TARGET_RANGE_COL, TARGET_SECOND_RANGE_COL]].astype(float)

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )
    return TrainBundle(X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test)


def _numeric_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Create a numeric preprocessing pipeline (median imputation + scaling)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipe, columns)],
        remainder="drop",
    )


def train_classifier(bundle: TrainBundle):
    """Train and select the best classifier using validation ROC-AUC."""
    cols = bundle.X_train.columns.tolist()

    x_tr, x_val, y_tr, y_val = train_test_split(
        bundle.X_train,
        bundle.y_cls_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=bundle.y_cls_train,
    )

    tree_model = Pipeline(
        steps=[
            ("prep", _numeric_preprocessor(cols)),
            ("clf", ExtraTreesClassifier(
                n_estimators=250,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced",
            )),
        ]
    )
    tree_model.fit(x_tr, y_tr)
    tree_val_proba = tree_model.predict_proba(x_val)[:, 1]
    tree_val_auc = float(roc_auc_score(y_val, tree_val_proba))

    # Candidate MLP settings for model selection.
    dnn_grid = [
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-4, "learning_rate_init": 1e-3},
        {"hidden_layer_sizes": (256, 128), "alpha": 5e-4, "learning_rate_init": 8e-4},
        {"hidden_layer_sizes": (128, 128, 64), "alpha": 1e-3, "learning_rate_init": 6e-4},
    ]

    best_dnn_cfg = None
    best_dnn_auc = -np.inf
    best_dnn_model = None
    best_dnn_loss_curve: list[float] | None = None

    for cfg in dnn_grid:
        candidate = Pipeline(
            steps=[
                ("prep", _numeric_preprocessor(cols)),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=cfg["hidden_layer_sizes"],
                    alpha=cfg["alpha"],
                    learning_rate_init=cfg["learning_rate_init"],
                    max_iter=220,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=RANDOM_STATE,
                )),
            ]
        )
        candidate.fit(x_tr, y_tr)
        val_proba = candidate.predict_proba(x_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_proba))
        if val_auc > best_dnn_auc:
            best_dnn_auc = val_auc
            best_dnn_cfg = cfg
            best_dnn_model = candidate
            best_dnn_loss_curve = list(candidate.named_steps["clf"].loss_curve_)

    candidate_scores = {
        "extra_trees_classifier": tree_val_auc,
        "dnn_mlp_classifier": float(best_dnn_auc),
    }
    selected_name = max(candidate_scores, key=candidate_scores.get)
    selected_val_auc = float(candidate_scores[selected_name])

    tree_model.fit(bundle.X_train, bundle.y_cls_train)
    if best_dnn_model is not None:
        best_dnn_model.fit(bundle.X_train, bundle.y_cls_train)

    if selected_name == "extra_trees_classifier":
        model = tree_model
        nn_loss_curve = None
    else:
        assert best_dnn_model is not None
        model = best_dnn_model
        nn_loss_curve = best_dnn_loss_curve

    pred = model.predict(bundle.X_test)
    proba = model.predict_proba(bundle.X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(bundle.y_cls_test, pred)),
        "precision": float(precision_score(bundle.y_cls_test, pred)),
        "recall": float(recall_score(bundle.y_cls_test, pred)),
        "f1": float(f1_score(bundle.y_cls_test, pred)),
        "roc_auc": float(roc_auc_score(bundle.y_cls_test, proba)),
        "task": "PATH_PAIR_CLASS (0=LOS/NLOS, 1=NLOS/NLOS)",
        "selected_model": selected_name,
        "validation_roc_auc": selected_val_auc,
        "best_dnn_config": str(best_dnn_cfg) if best_dnn_cfg is not None else "N/A",
    }
    cm = confusion_matrix(bundle.y_cls_test, pred)
    report = classification_report(bundle.y_cls_test, pred, output_dict=True)
    return model, pred, proba, metrics, cm, pd.DataFrame(report).T, candidate_scores, nn_loss_curve


def train_regressor(bundle: TrainBundle):
    """Train and select the best regressor using validation average R2."""
    cols = bundle.X_train.columns.tolist()

    # Compare baseline/tuned tree models and an MLP regressor.
    X_tr, X_val, y_tr, y_val = train_test_split(
        bundle.X_train,
        bundle.y_reg_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
    )

    rf_estimator = RandomForestRegressor(
        n_estimators=420,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=1,
        min_samples_split=4,
        max_features="sqrt",
        max_depth=24,
    )
    baseline_rf_estimator = RandomForestRegressor(
        n_estimators=220,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    et_estimator = ExtraTreesRegressor(
        n_estimators=520,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=1,
        min_samples_split=3,
        max_features="sqrt",
        max_depth=None,
    )

    # Candidate MLP settings for model selection.
    dnn_grid = [
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-4, "learning_rate_init": 1e-3},
        {"hidden_layer_sizes": (256, 128), "alpha": 5e-4, "learning_rate_init": 8e-4},
        {"hidden_layer_sizes": (128, 128, 64), "alpha": 1e-3, "learning_rate_init": 6e-4},
    ]

    baseline_rf_model = Pipeline(steps=[("prep", _numeric_preprocessor(cols)), ("reg", baseline_rf_estimator)])
    rf_model = Pipeline(steps=[("prep", _numeric_preprocessor(cols)), ("reg", rf_estimator)])
    et_model = Pipeline(steps=[("prep", _numeric_preprocessor(cols)), ("reg", et_estimator)])

    baseline_rf_model.fit(X_tr, y_tr)
    rf_model.fit(X_tr, y_tr)
    et_model.fit(X_tr, y_tr)

    baseline_rf_val_pred = baseline_rf_model.predict(X_val)
    rf_val_pred = rf_model.predict(X_val)
    et_val_pred = et_model.predict(X_val)
    blend_val_pred = 0.5 * rf_val_pred + 0.5 * et_val_pred

    best_dnn_cfg = None
    best_dnn_r2 = -np.inf
    best_dnn_model = None
    best_dnn_loss_curve: list[float] | None = None

    for cfg in dnn_grid:
        dnn_model = Pipeline(
            steps=[
                ("prep", _numeric_preprocessor(cols)),
                ("reg", MLPRegressor(
                    hidden_layer_sizes=cfg["hidden_layer_sizes"],
                    alpha=cfg["alpha"],
                    learning_rate_init=cfg["learning_rate_init"],
                    max_iter=280,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=RANDOM_STATE,
                )),
            ]
        )
        dnn_model.fit(X_tr, y_tr)
        dnn_val_pred = dnn_model.predict(X_val)
        dnn_val_r2 = float(r2_score(y_val, dnn_val_pred, multioutput="uniform_average"))
        if dnn_val_r2 > best_dnn_r2:
            best_dnn_r2 = dnn_val_r2
            best_dnn_cfg = cfg
            best_dnn_model = dnn_model
            best_dnn_loss_curve = list(dnn_model.named_steps["reg"].loss_curve_)

    val_scores = {
        "random_forest_baseline": float(r2_score(y_val, baseline_rf_val_pred, multioutput="uniform_average")),
        "random_forest_tuned": float(r2_score(y_val, rf_val_pred, multioutput="uniform_average")),
        "extra_trees_tuned": float(r2_score(y_val, et_val_pred, multioutput="uniform_average")),
        "rf_et_blend": float(r2_score(y_val, blend_val_pred, multioutput="uniform_average")),
        "dnn_mlp_regressor": float(best_dnn_r2),
    }
    best_name = max(val_scores, key=val_scores.get)
    best_val_r2 = val_scores[best_name]

    # Refit on full training set and evaluate on held-out test set.
    baseline_rf_model.fit(bundle.X_train, bundle.y_reg_train)
    rf_model.fit(bundle.X_train, bundle.y_reg_train)
    et_model.fit(bundle.X_train, bundle.y_reg_train)
    if best_dnn_model is not None:
        best_dnn_model.fit(bundle.X_train, bundle.y_reg_train)
    baseline_rf_test_pred = baseline_rf_model.predict(bundle.X_test)
    rf_test_pred = rf_model.predict(bundle.X_test)
    et_test_pred = et_model.predict(bundle.X_test)

    if best_name == "random_forest_baseline":
        pred = baseline_rf_test_pred
        best_model = baseline_rf_model
    elif best_name == "random_forest_tuned":
        pred = rf_test_pred
        best_model: Any = rf_model
    elif best_name == "extra_trees_tuned":
        pred = et_test_pred
        best_model = et_model
    elif best_name == "dnn_mlp_regressor":
        assert best_dnn_model is not None
        pred = best_dnn_model.predict(bundle.X_test)
        best_model = best_dnn_model
        reg_loss_curve = best_dnn_loss_curve
    else:
        pred = 0.5 * rf_test_pred + 0.5 * et_test_pred
        best_model = {
            "type": "rf_et_blend",
            "rf_model": rf_model,
            "et_model": et_model,
        }
        reg_loss_curve = None

    if best_name in {"random_forest_baseline", "random_forest_tuned", "extra_trees_tuned"}:
        reg_loss_curve = None

    target_cols = bundle.y_reg_test.columns.tolist()
    y_true = bundle.y_reg_test.to_numpy()
    pred_arr = np.asarray(pred)
    rmse_by_target = np.sqrt(np.mean((y_true - pred_arr) ** 2, axis=0))
    mae_by_target = np.mean(np.abs(y_true - pred_arr), axis=0)
    r2_by_target = [
        float(r2_score(bundle.y_reg_test[col], pred_arr[:, i])) for i, col in enumerate(target_cols)
    ]

    metrics = {
        "task": "Two-path distance estimation (RANGE and SECOND_PATH_RANGE)",
        "rmse_range": float(rmse_by_target[0]),
        "rmse_second_path": float(rmse_by_target[1]),
        "mae_range": float(mae_by_target[0]),
        "mae_second_path": float(mae_by_target[1]),
        "r2_range": float(r2_by_target[0]),
        "r2_second_path": float(r2_by_target[1]),
        "rmse_avg": float(np.mean(rmse_by_target)),
        "mae_avg": float(np.mean(mae_by_target)),
        "r2_avg": float(np.mean(r2_by_target)),
        "selected_model": str(best_name),
        "validation_r2": float(best_val_r2),
        "best_dnn_config": str(best_dnn_cfg) if best_dnn_cfg is not None else "N/A",
    }
    return best_model, pred, metrics, val_scores, reg_loss_curve


def feature_importance_from_pipeline(
    model,
    feature_names: list[str],
    X_eval: pd.DataFrame | None = None,
    y_eval: pd.Series | pd.DataFrame | None = None,
    task: str = "classification",
) -> pd.DataFrame:
    """Return feature importance from native model scores or permutation fallback."""
    if isinstance(model, dict) and model.get("type") == "rf_et_blend":
        rf_estimator = model["rf_model"].named_steps["reg"]
        et_estimator = model["et_model"].named_steps["reg"]
        imp = 0.5 * rf_estimator.feature_importances_ + 0.5 * et_estimator.feature_importances_
        return pd.DataFrame({
            "feature": feature_names,
            "importance": imp,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    estimator = model.named_steps[list(model.named_steps.keys())[-1]]
    if hasattr(estimator, "feature_importances_"):
        imp = pd.DataFrame({
            "feature": feature_names,
            "importance": estimator.feature_importances_,
        }).sort_values("importance", ascending=False)
        return imp.reset_index(drop=True)

    # Fallback for models without native importance (for example MLP).
    if X_eval is None or y_eval is None:
        return pd.DataFrame(columns=["feature", "importance"])

    scoring = "roc_auc" if task == "classification" else "r2"
    result = permutation_importance(
        model,
        X_eval,
        y_eval,
        n_repeats=5,
        random_state=RANDOM_STATE,
        scoring=scoring,
        n_jobs=-1,
    )
    imp = pd.DataFrame({
        "feature": feature_names,
        "importance": result.importances_mean,
    }).sort_values("importance", ascending=False)
    return imp.reset_index(drop=True)


def save_model(model, path: str) -> None:
    """Serialize a trained model object to disk using joblib."""
    joblib.dump(model, path)
