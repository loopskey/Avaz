"""Utilities for loading MICM dataset metadata and preparing training splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class DatasetPaths:
    """Container describing where the dataset assets live on disk."""

    audio_dir: Path
    metadata_path: Path

    @classmethod
    def from_strings(cls, audio_dir: str, metadata_path: str) -> "DatasetPaths":
        return cls(Path(audio_dir).expanduser(), Path(metadata_path).expanduser())

    def validate(self) -> None:
        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio directory not found: {self.audio_dir}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")


def load_metadata(paths: DatasetPaths, audio_column: str = "filename") -> pd.DataFrame:
    """Load the MICM metadata file and attach fully-qualified audio paths.

    Parameters
    ----------
    paths:
        DatasetPaths describing where the audio files and metadata live.
    audio_column:
        Name of the column inside the metadata file that contains audio filenames.

    Returns
    -------
    pd.DataFrame
        A dataframe containing at least two columns: ``audio_path`` and ``dastgah``.
    """

    paths.validate()
    metadata = pd.read_csv(paths.metadata_path)
    if "dastgah" not in metadata.columns:
        raise ValueError("Metadata file must contain a 'dastgah' column with labels.")

    if audio_column not in metadata.columns:
        raise ValueError(f"Metadata is missing the '{audio_column}' column for audio filenames.")

    metadata = metadata.copy()
    metadata["audio_path"] = metadata[audio_column].apply(lambda name: str(paths.audio_dir / name))

    missing = [path for path in metadata["audio_path"] if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Some audio files listed in the metadata were not found on disk. "
            f"Examples include: {missing[:5]}"
        )

    return metadata[["audio_path", "dastgah"]]


def stratified_split(
    metadata: pd.DataFrame,
    test_size: float = 0.2,
    random_state: Optional[int] = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the metadata into train/test folds while preserving dastgah ratios."""

    train_meta, test_meta = train_test_split(
        metadata,
        test_size=test_size,
        random_state=random_state,
        stratify=metadata["dastgah"],
    )
    return train_meta.reset_index(drop=True), test_meta.reset_index(drop=True)


def kfold_split(
    metadata: pd.DataFrame,
    n_splits: int = 5,
    random_state: Optional[int] = 42,
    shuffle: bool = True,
) -> Iterable[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield stratified K-fold splits over the metadata."""

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    labels = metadata["dastgah"]
    for train_idx, test_idx in splitter.split(metadata, labels):
        train_meta = metadata.iloc[train_idx].reset_index(drop=True)
        test_meta = metadata.iloc[test_idx].reset_index(drop=True)
        yield train_meta, test_meta
