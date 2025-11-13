"""Feature extraction helpers for dastgah classification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import librosa
import numpy as np
import pandas as pd


@dataclass
class FeatureConfig:
    sample_rate: int = 22_050
    duration: Optional[float] = None
    hop_length: int = 512
    n_mfcc: int = 20
    n_mels: int = 128
    fmin: float = 20.0
    fmax: Optional[float] = None


def load_audio(path: str, config: FeatureConfig) -> np.ndarray:
    """Load audio from ``path`` with librosa using the desired configuration."""

    waveform, _ = librosa.load(
        path,
        sr=config.sample_rate,
        mono=True,
        duration=config.duration,
    )
    return waveform


def _aggregate_feature_matrix(matrix: np.ndarray) -> Dict[str, float]:
    stats = {}
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]
    feature_means = matrix.mean(axis=1)
    feature_stds = matrix.std(axis=1)
    feature_medians = np.median(matrix, axis=1)
    for idx, (mean, std, median) in enumerate(zip(feature_means, feature_stds, feature_medians)):
        stats[f"mean_{idx}"] = float(mean)
        stats[f"std_{idx}"] = float(std)
        stats[f"median_{idx}"] = float(median)
    return stats


def extract_features(path: str, config: FeatureConfig) -> Dict[str, float]:
    waveform = load_audio(path, config)
    if len(waveform) == 0:
        raise ValueError(f"Loaded empty waveform from {path}")

    stft = np.abs(
        librosa.stft(waveform, hop_length=config.hop_length)
    )
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel),
        sr=config.sample_rate,
        n_mfcc=config.n_mfcc,
    )
    chroma = librosa.feature.chroma_cqt(y=waveform, sr=config.sample_rate)
    spectral_centroid = librosa.feature.spectral_centroid(S=stft, sr=config.sample_rate)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(S=stft, sr=config.sample_rate)
    rolloff = librosa.feature.spectral_rolloff(S=stft, sr=config.sample_rate)
    zero_cross = librosa.feature.zero_crossing_rate(waveform)

    features: Dict[str, float] = {}
    for prefix, matrix in [
        ("mfcc", mfcc),
        ("mel", mel),
        ("chroma", chroma),
        ("centroid", spectral_centroid),
        ("bandwidth", spectral_bandwidth),
        ("rolloff", rolloff),
        ("zcr", zero_cross),
    ]:
        aggregated = _aggregate_feature_matrix(matrix)
        features.update({f"{prefix}_{key}": value for key, value in aggregated.items()})

    return features


def extract_dataset_features(
    metadata: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
) -> pd.DataFrame:
    config = config or FeatureConfig()
    feature_rows: List[Dict[str, float]] = []
    labels: List[str] = []
    for _, row in metadata.iterrows():
        feats = extract_features(row["audio_path"], config)
        feature_rows.append(feats)
        labels.append(row["dastgah"])

    features_df = pd.DataFrame(feature_rows)
    features_df["dastgah"] = labels
    return features_df
