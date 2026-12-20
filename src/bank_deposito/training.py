"""Training kandidat model dan pencatatan MLflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .cleaning import BankDepositCleaner
from .schema import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS
from .storage import load_clean_customers

MODEL_VERSION = "bank-deposito-champion-v1"


def _preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = []
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps) if numeric_steps else "passthrough"
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ],
        verbose_feature_names_out=False,
    )


def candidate_models(random_state: int = 42) -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    return {
        "logistic_regression_c1": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(True)),
                    (
                        "model",
                        LogisticRegression(
                            C=1.0,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {"model_type": "logistic_regression", "C": 1.0, "class_weight": "balanced"},
        ),
        "logistic_regression_c01": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(True)),
                    (
                        "model",
                        LogisticRegression(
                            C=0.1,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {"model_type": "logistic_regression", "C": 0.1, "class_weight": "balanced"},
        ),
        "random_forest": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(False)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            min_samples_leaf=2,
                            class_weight="balanced_subsample",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "model_type": "random_forest",
                "n_estimators": 300,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
            },
        ),
        "hist_gradient_boosting": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(False)),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_iter=300,
                            max_leaf_nodes=31,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model_type": "hist_gradient_boosting",
                "learning_rate": 0.05,
                "max_iter": 300,
                "max_leaf_nodes": 31,
            },
        ),
    }


def choose_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    """Pilih threshold validation dengan F2 agar calon nasabah lebih tertangkap."""
    candidates = np.unique(np.quantile(probability, np.linspace(0.01, 0.99, 199)))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        predicted = (probability >= threshold).astype(int)
        score = fbeta_score(y_true, predicted, beta=2, zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def calculate_metrics(
    y_true: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, Any]:
    predicted = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "f2": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, predicted).tolist(),
        "flagged": int(predicted.sum()),
        "rows": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
    }


def _fingerprint(frame: pd.DataFrame) -> str:
    columns = [*FEATURE_COLUMNS, "label"]
    payload = frame[columns].sort_values(FEATURE_COLUMNS).to_csv(index=False).encode()
    return hashlib.sha256(payload).hexdigest()


def train_models(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    random_state: int = 42,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str = "bank-deposito-final-project",
    registered_model_name: str = "bank-deposito-champion",
) -> dict[str, Any]:
    frame = frame.copy()
    if "label" not in frame.columns:
        frame["label"] = (frame["y"] == "yes").astype(int)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    train, holdout = train_test_split(
        frame,
        test_size=0.4,
        random_state=random_state,
        stratify=frame["label"],
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.5,
        random_state=random_state,
        stratify=holdout["label"],
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _fingerprint(frame)

    mlflow_module = None
    mlflow_status = "not_requested"
    if mlflow_tracking_uri:
        try:
            import mlflow as mlflow_module  # type: ignore[no-redef]

            mlflow_module.set_tracking_uri(mlflow_tracking_uri)
            mlflow_module.set_experiment(mlflow_experiment)
            mlflow_status = "tracking_enabled"
        except ImportError:
            mlflow_status = "package_not_installed_local_fallback"

    experiments: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    run_ids: dict[str, str] = {}

    for name, (pipeline, params) in candidate_models(random_state).items():
        pipeline.fit(train[FEATURE_COLUMNS], train["label"])
        validation_probability = pipeline.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
        threshold = choose_threshold(validation["label"].to_numpy(), validation_probability)
        validation_metrics = calculate_metrics(
            validation["label"].to_numpy(), validation_probability, threshold
        )
        test_probability = pipeline.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        test_metrics = calculate_metrics(test["label"].to_numpy(), test_probability, threshold)
        experiment = {
            "name": name,
            "params": params,
            "threshold_from_validation": threshold,
            "validation": validation_metrics,
            "test": test_metrics,
        }
        experiments.append(experiment)
        fitted[name] = pipeline

        if mlflow_module is not None:
            with mlflow_module.start_run(run_name=name) as run:
                run_ids[name] = run.info.run_id
                mlflow_module.log_params(
                    {
                        **params,
                        "random_state": random_state,
                        "threshold": threshold,
                        "data_fingerprint": fingerprint,
                        "feature_count": len(FEATURE_COLUMNS),
                    }
                )
                mlflow_module.log_metrics(
                    {
                        f"validation_{key}": value
                        for key, value in validation_metrics.items()
                        if isinstance(value, (int, float))
                    }
                )
                mlflow_module.log_metrics(
                    {
                        f"test_{key}": value
                        for key, value in test_metrics.items()
                        if isinstance(value, (int, float))
                    }
                )
                input_example = train[FEATURE_COLUMNS].head(3).copy()
                for column in NUMERIC_COLUMNS:
                    input_example[column] = input_example[column].astype(float)
                mlflow_module.sklearn.log_model(
                    sk_model=pipeline,
                    name="model",
                    serialization_format="cloudpickle",
                    input_example=input_example,
                )

    champion = max(
        experiments,
        key=lambda item: (item["validation"]["f2"], item["validation"]["roc_auc"]),
    )
    champion_name = champion["name"]

    registry_status = "not_requested"
    if mlflow_module is not None:
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient()
            try:
                client.create_registered_model(registered_model_name)
            except Exception:
                pass
            version = client.create_model_version(
                name=registered_model_name,
                source=f"runs:/{run_ids[champion_name]}/model",
                run_id=run_ids[champion_name],
            )
            client.set_registered_model_alias(
                registered_model_name, "champion", version.version
            )
            registry_status = f"registered_version_{version.version}_alias_champion"
        except Exception as exc:
            registry_status = f"registry_failed_{type(exc).__name__}"

    transformed = fitted[champion_name].named_steps["preprocess"].transform(
        train[FEATURE_COLUMNS].head(1)
    )
    metadata = {
        "model_name": champion_name,
        "model_version": MODEL_VERSION,
        "threshold": champion["threshold_from_validation"],
        "threshold_source": "validation_f2",
        "feature_columns": FEATURE_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "transformed_feature_count": int(transformed.shape[1]),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "data_fingerprint": fingerprint,
        "split_rows": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
        },
        "champion_validation": champion["validation"],
        "champion_test": champion["test"],
        "experiments": experiments,
        "mlflow_status": mlflow_status,
        "mlflow_registry_status": registry_status,
        "registered_model_name": registered_model_name if mlflow_module else None,
        "mlflow_run_ids": run_ids,
        "leakage_note": "duration dibuang sebelum training",
    }
    bundle = {
        "pipeline": fitted[champion_name],
        "threshold": champion["threshold_from_validation"],
        "feature_columns": FEATURE_COLUMNS,
        "model_name": champion_name,
        "model_version": MODEL_VERSION,
        "metadata": metadata,
    }
    artifact_path = output_dir / "champion.joblib"
    metadata_path = output_dir / "champion_metadata.json"
    experiments_path = output_dir / "experiments.json"
    joblib.dump(bundle, artifact_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    experiments_path.write_text(json.dumps(experiments, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata["artifact_path"] = str(artifact_path)
    metadata["metadata_path"] = str(metadata_path)
    metadata["experiments_path"] = str(experiments_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih kandidat model Bank Deposito")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--database-url")
    source.add_argument("--input-csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI") or None,
    )
    args = parser.parse_args()

    if args.database_url:
        frame = load_clean_customers(args.database_url)
    else:
        frame = BankDepositCleaner.from_csv(args.input_csv).clean().clean
    metadata = train_models(
        frame,
        args.output_dir,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
