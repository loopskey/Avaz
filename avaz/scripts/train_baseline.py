"""Command-line entry point for training a dastgah classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from avaz.dataset import DatasetPaths, load_metadata, stratified_split
from avaz.features import FeatureConfig, extract_dataset_features
from avaz.training import TrainingConfig, save_confusion_matrix, save_report, train_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", help="Directory containing the MICM audio files")
    parser.add_argument("metadata", help="CSV file with at least 'filename' and 'dastgah' columns")
    parser.add_argument("output", help="Directory to store extracted features and trained model")
    parser.add_argument("--duration", type=float, default=None, help="Limit each clip to the first N seconds")
    parser.add_argument("--sample-rate", type=int, default=22_050, help="Target sample rate")
    parser.add_argument("--test-size", type=float, default=0.2, help="Hold-out ratio for evaluation")
    parser.add_argument("--grid-search", action="store_true", help="Run an SVM hyperparameter search")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_paths = DatasetPaths.from_strings(args.audio_dir, args.metadata)
    metadata = load_metadata(dataset_paths)

    train_meta, test_meta = stratified_split(metadata, test_size=args.test_size)

    feature_config = FeatureConfig(sample_rate=args.sample_rate, duration=args.duration)
    train_features = extract_dataset_features(train_meta, feature_config)
    test_features = extract_dataset_features(test_meta, feature_config)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_features_path = output_dir / "train_features.csv"
    test_features_path = output_dir / "test_features.csv"
    train_features.to_csv(train_features_path, index=False)
    test_features.to_csv(test_features_path, index=False)

    training_config = TrainingConfig(output_dir=output_dir)
    artifacts = train_classifier(
        train_features,
        training_config,
        perform_search=args.grid_search,
        evaluation_features=test_features,
        evaluation_split_name="test",
    )

    report_path = save_report(artifacts)
    confusion_path = save_confusion_matrix(artifacts)

    summary = {
        "train_features": str(train_features_path),
        "test_features": str(test_features_path),
        "model_path": str(artifacts.model_path),
        "report_path": str(report_path),
        "confusion_matrix_path": str(confusion_path),
        "evaluation_split": artifacts.evaluation.split_name,
    }

    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("Training complete. Summary written to", summary_path)


if __name__ == "__main__":
    main()
