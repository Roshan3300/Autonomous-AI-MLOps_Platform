from __future__ import annotations

import time
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = XGBRegressor = None
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:
    LGBMClassifier = LGBMRegressor = None


def detect_task(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        unique = series.dropna().nunique()
        if unique <= 20 and (unique / max(len(series.dropna()), 1)) < 0.05:
            return "classification"
        return "classification" if series.dtype.kind in "biu" and unique <= 20 else "regression"
    return "classification"


def train_dataset(csv_path: Path, target: str, task_type: str | None, experiment_name: str, artifact_dir: Path) -> dict:
    df = pd.read_csv(csv_path)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' was not found in the dataset")
    df = df.dropna(subset=[target])
    if df.shape[0] < 20:
        raise ValueError("At least 20 rows with a valid target are required")

    task = task_type or detect_task(df[target])
    if task not in {"classification", "regression"}:
        raise ValueError("Task type must be classification or regression")
    X = df.drop(columns=[target])
    y = df[target]
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required")
    if task == "classification" and y.nunique() < 2:
        raise ValueError("Classification requires at least two target classes")
    stratify = y if task == "classification" and y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

    if task == "classification":
        models = {
            "logistic_regression": LogisticRegression(max_iter=1000),
            "decision_tree": DecisionTreeClassifier(random_state=42),
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "extra_trees": ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        }
        if XGBClassifier:
            models["xgboost"] = XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss")
        if LGBMClassifier:
            models["lightgbm"] = LGBMClassifier(n_estimators=100, random_state=42, verbosity=-1)
        primary = "f1"
    else:
        models = {
            "linear_regression": LinearRegression(),
            "ridge": Ridge(),
            "decision_tree": DecisionTreeRegressor(random_state=42),
            "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "extra_trees": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        }
        if XGBRegressor:
            models["xgboost"] = XGBRegressor(n_estimators=100, random_state=42)
        if LGBMRegressor:
            models["lightgbm"] = LGBMRegressor(n_estimators=100, random_state=42, verbosity=-1)
        primary = "r2"

    results = []
    started = time.perf_counter()
    for name, estimator in models.items():
        try:
            pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            if task == "classification":
                average = "weighted"
                metrics = {
                    "accuracy": float(accuracy_score(y_test, pred)),
                    "precision": float(precision_score(y_test, pred, average=average, zero_division=0)),
                    "recall": float(recall_score(y_test, pred, average=average, zero_division=0)),
                    "f1": float(f1_score(y_test, pred, average=average, zero_division=0)),
                }
                if y.nunique() == 2 and hasattr(pipeline, "predict_proba"):
                    prob = pipeline.predict_proba(X_test)[:, 1]
                    metrics["roc_auc"] = float(roc_auc_score(y_test, prob))
                metrics["confusion_matrix"] = confusion_matrix(y_test, pred).tolist()
                rank = metrics["f1"]
            else:
                metrics = {
                    "mae": float(mean_absolute_error(y_test, pred)),
                    "mse": float(mean_squared_error(y_test, pred)),
                    "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
                    "r2": float(r2_score(y_test, pred)),
                }
                rank = metrics["r2"]
            results.append({"name": name, "metrics": metrics, "pipeline": pipeline, "rank": rank})
        except Exception as exc:
            results.append({"name": name, "metrics": {"error": str(exc)}, "rank": -1e9})

    valid = [r for r in results if "error" not in r["metrics"]]
    if not valid:
        raise ValueError("No models could be trained successfully")
    best = max(valid, key=lambda r: r["rank"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{experiment_name.replace(' ', '_')}_{best['name']}.joblib"
    joblib.dump(best["pipeline"], artifact_path)
    duration = time.perf_counter() - started
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        tracking_uri = (artifact_dir.parent / "mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("autonomous-mlops")
    with mlflow.start_run(run_name=experiment_name) as run:
        mlflow.log_params({
            "task_type": task,
            "target": target,
            "best_model": best["name"],
            "random_seed": 42,
            "rows": int(len(df)),
            "features": int(X.shape[1]),
            "test_size": 0.2,
        })
        for key, value in best["metrics"].items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                mlflow.log_metric(f"best_{key}", float(value))
        for result in results:
            for key, value in result["metrics"].items():
                if isinstance(value, (int, float)) and np.isfinite(value):
                    mlflow.log_metric(f"{result['name']}_{key}", float(value))
        mlflow.log_artifact(str(artifact_path), artifact_path="model")
        mlflow.log_dict(
            {"best_model": best["name"], "metrics": best["metrics"],
             "comparison": [{"name": r["name"], "metrics": r["metrics"]} for r in results]},
            "evaluation.json",
        )
    return {
        "task_type": task,
        "primary_metric": primary,
        "best_model": best["name"],
        "artifact_path": str(artifact_path),
        "metrics": best["metrics"],
        "duration_seconds": duration,
        "comparison": [
            {"name": r["name"], "metrics": r["metrics"]}
            for r in results
        ],
        "feature_columns": X.columns.tolist(),
        "target": target,
        "mlflow_run_id": run.info.run_id,
    }
