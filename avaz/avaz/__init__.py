"""Utilities for dastgah classification experiments."""
from .dataset import DatasetPaths, kfold_split, load_metadata, stratified_split
from .features import FeatureConfig, extract_dataset_features, extract_features
from .training import (
    EvaluationResults,
    TrainingArtifacts,
    TrainingConfig,
    build_pipeline,
    save_confusion_matrix,
    save_report,
    train_classifier,
)

__all__ = [
    "DatasetPaths",
    "kfold_split",
    "load_metadata",
    "stratified_split",
    "FeatureConfig",
    "extract_dataset_features",
    "extract_features",
    "EvaluationResults",
    "TrainingArtifacts",
    "TrainingConfig",
    "build_pipeline",
    "save_confusion_matrix",
    "save_report",
    "train_classifier",
]
