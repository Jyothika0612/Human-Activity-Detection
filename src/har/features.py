from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


def extract_statistical_features(x_seq: np.ndarray, signal_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    feature_blocks = []
    feature_names: List[str] = []

    reducers = {
        "mean": lambda a: np.mean(a, axis=1),
        "std": lambda a: np.std(a, axis=1),
        "min": lambda a: np.min(a, axis=1),
        "max": lambda a: np.max(a, axis=1),
        "energy": lambda a: np.mean(np.square(a), axis=1),
    }

    for reducer_name, reducer_fn in reducers.items():
        block = reducer_fn(x_seq)
        feature_blocks.append(block)
        feature_names.extend([f"{name}_{reducer_name}" for name in signal_names])

    x_features = np.concatenate(feature_blocks, axis=1).astype(np.float32)
    return x_features, feature_names


def scale_features(x_train: np.ndarray, x_test: np.ndarray):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, scaler


def scale_sequences(x_train_seq: np.ndarray, x_test_seq: np.ndarray):
    n_train, time_steps, n_channels = x_train_seq.shape
    n_test = x_test_seq.shape[0]

    scaler = StandardScaler()
    x_train_2d = x_train_seq.reshape(-1, n_channels)
    x_test_2d = x_test_seq.reshape(-1, n_channels)

    x_train_scaled = scaler.fit_transform(x_train_2d).reshape(n_train, time_steps, n_channels)
    x_test_scaled = scaler.transform(x_test_2d).reshape(n_test, time_steps, n_channels)
    return x_train_scaled.astype(np.float32), x_test_scaled.astype(np.float32), scaler
