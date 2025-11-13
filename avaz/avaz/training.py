"""Model training and evaluation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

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
class TrainingArtifacts:
    pipeline: Pipeline
    report: Dict[str, Dict[str, float]]
    confusion: np.ndarray
    label_order: np.ndarray
    model_path: Path


def build_pipeline() -> Pipeline:
    scaler = StandardScaler()
    classifier = SVC(probability=True)
    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", classifier),
    ])
    return pipeline


def train_classifier(
    features: pd.DataFrame,
    config: TrainingConfig,
    perform_search: bool = False,
) -> TrainingArtifacts:
    config.ensure_output_dir()

    X = features.drop(columns=["dastgah"])
    y = features["dastgah"]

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
        search.fit(X, y)
        pipeline = search.best_estimator_
    else:
        pipeline.set_params(
            classifier__C=config.C,
            classifier__gamma=config.gamma,
            classifier__kernel=config.kernel,
            classifier__probability=config.probability,
        )
        pipeline.fit(X, y)

    predictions = pipeline.predict(X)
    report = classification_report(y, predictions, output_dict=True)
    label_order = np.unique(y)
    confusion = confusion_matrix(y, predictions, labels=label_order)

    model_path = config.output_dir / "dastgah_classifier.joblib"
    joblib.dump(pipeline, model_path)

    return TrainingArtifacts(
        pipeline=pipeline,
        report=report,
        confusion=confusion,
        label_order=label_order,
        model_path=model_path,
    )


def save_report(artifacts: TrainingArtifacts) -> Path:
    report_path = artifacts.model_path.with_name("training_report.csv")
    report_df = pd.DataFrame(artifacts.report).T
    report_df.to_csv(report_path)
    return report_path


def save_confusion_matrix(artifacts: TrainingArtifacts) -> Path:
    confusion_path = artifacts.model_path.with_name("confusion_matrix.csv")
    confusion_df = pd.DataFrame(
        artifacts.confusion,
        index=artifacts.label_order,
        columns=artifacts.label_order,
    )
    confusion_df.to_csv(confusion_path)
    return confusion_path
