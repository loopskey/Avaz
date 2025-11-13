"""Model training and evaluation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class TrainingConfig:
    output_dir: Path
    probability: bool = True
    kernel: str = "rbf"
    C: float = 10.0
    gamma: str = "scale"
    cv_folds: int = 5

    def ensure_output_dir(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class EvaluationResults:
    """Holds evaluation metrics for a single split."""

    split_name: str
    report: Dict[str, Dict[str, float]]
    confusion: np.ndarray
    label_order: np.ndarray


@dataclass
class TrainingArtifacts:
    pipeline: Pipeline
    model_path: Path
    evaluation: EvaluationResults


def build_pipeline() -> Pipeline:
    scaler = StandardScaler()
    classifier = SVC(probability=True)
    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", classifier),
    ])
    return pipeline


def _split_features(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and labels, validating the ``dastgah`` column exists."""

    if "dastgah" not in features.columns:
        raise KeyError("Expected a 'dastgah' column containing labels.")

    X = features.drop(columns=["dastgah"])
    y = features["dastgah"]
    return X, y


def train_classifier(
    features: pd.DataFrame,
    config: TrainingConfig,
    perform_search: bool = False,
    evaluation_features: Optional[pd.DataFrame] = None,
    evaluation_split_name: str = "test",
) -> TrainingArtifacts:
    config.ensure_output_dir()

    X_train, y_train = _split_features(features)

    pipeline = build_pipeline()

    if perform_search:
        param_grid = {
            "classifier__C": [0.1, 1.0, 10.0, 100.0],
            "classifier__gamma": ["scale", "auto"],
            "classifier__kernel": ["rbf", "poly"],
        }
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=config.cv_folds,
            scoring="f1_macro",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
    else:
        pipeline.set_params(
            classifier__C=config.C,
            classifier__gamma=config.gamma,
            classifier__kernel=config.kernel,
            classifier__probability=config.probability,
        )
        pipeline.fit(X_train, y_train)

    evaluation_df = evaluation_features if evaluation_features is not None else features
    X_eval, y_eval = _split_features(evaluation_df)
    missing_columns = [col for col in X_train.columns if col not in X_eval.columns]
    if missing_columns:
        preview = ", ".join(missing_columns[:5])
        raise KeyError(
            "Evaluation features are missing columns produced during training: "
            f"{preview}"
        )
    X_eval = X_eval.reindex(columns=X_train.columns)

    predictions = pipeline.predict(X_eval)
    report = classification_report(y_eval, predictions, output_dict=True)
    label_order = np.unique(y_eval)
    confusion = confusion_matrix(y_eval, predictions, labels=label_order)
    evaluation = EvaluationResults(
        split_name=evaluation_split_name,
        report=report,
        confusion=confusion,
        label_order=label_order,
    )

    model_path = config.output_dir / "dastgah_classifier.joblib"
    joblib.dump(pipeline, model_path)

    return TrainingArtifacts(
        pipeline=pipeline,
        model_path=model_path,
        evaluation=evaluation,
    )


def save_report(artifacts: TrainingArtifacts) -> Path:
    filename = f"{artifacts.evaluation.split_name}_report.csv"
    report_path = artifacts.model_path.with_name(filename)
    report_df = pd.DataFrame(artifacts.evaluation.report).T
    report_df.to_csv(report_path)
    return report_path


def save_confusion_matrix(artifacts: TrainingArtifacts) -> Path:
    filename = f"{artifacts.evaluation.split_name}_confusion_matrix.csv"
    confusion_path = artifacts.model_path.with_name(filename)
    confusion_df = pd.DataFrame(
        artifacts.evaluation.confusion,
        index=artifacts.evaluation.label_order,
        columns=artifacts.evaluation.label_order,
    )
    confusion_df.to_csv(confusion_path)
    return confusion_path
