from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


UCI_HAR_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
]


@dataclass
class HARDataBundle:
    x_train_seq: np.ndarray
    y_train: np.ndarray
    x_test_seq: np.ndarray
    y_test: np.ndarray
    label_map: Dict[int, str]
    selected_signals: List[str]


def _dataset_root(data_dir: Path) -> Path:
    return data_dir / "UCI HAR Dataset"


def download_uci_har(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    root = _dataset_root(data_dir)
    if (root / "activity_labels.txt").exists():
        return root

    zip_path = data_dir / "uci_har.zip"
    last_error = None
    for url in UCI_HAR_URLS:
        try:
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(data_dir)
            break
        except Exception as exc:
            last_error = exc
            zip_path.unlink(missing_ok=True)
    else:
        raise RuntimeError("Failed to download/extract UCI HAR dataset") from last_error

    if not (root / "activity_labels.txt").exists():
        for candidate in data_dir.glob("**/activity_labels.txt"):
            return candidate.parent
        raise FileNotFoundError("UCI HAR extracted, but activity_labels.txt not found")

    zip_path.unlink(missing_ok=True)
    return root


def load_activity_labels(root: Path) -> Dict[int, str]:
    labels = {}
    with open(root / "activity_labels.txt", "r", encoding="utf-8") as file:
        for line in file:
            index_str, name = line.strip().split(maxsplit=1)
            labels[int(index_str) - 1] = name.lower().replace("_", " ")
    return labels


def _signal_files(include_total_acc: bool) -> List[str]:
    base = [
        "body_acc_x",
        "body_acc_y",
        "body_acc_z",
        "body_gyro_x",
        "body_gyro_y",
        "body_gyro_z",
    ]
    if include_total_acc:
        base.extend(["total_acc_x", "total_acc_y", "total_acc_z"])
    return base


def load_raw_sequences(root: Path, split: str, include_total_acc: bool = False) -> Tuple[np.ndarray, List[str]]:
    signal_dir = root / split / "Inertial Signals"
    signal_names = _signal_files(include_total_acc)
    channels = []

    for signal in signal_names:
        signal_path = signal_dir / f"{signal}_{split}.txt"
        data = np.loadtxt(signal_path)
        channels.append(data[:, :, np.newaxis])

    x_seq = np.concatenate(channels, axis=2)
    return x_seq.astype(np.float32), signal_names


def load_labels(root: Path, split: str) -> np.ndarray:
    y = np.loadtxt(root / split / f"y_{split}.txt").astype(int) - 1
    return y


def _requested_activity_profile() -> Dict[int, str]:
    return {
        0: "walking",
        1: "climbing stairs",
        2: "jogging (proxy: walking downstairs)",
        3: "sitting",
        4: "standing",
        5: "lying down",
    }


def _uci_activity_profile() -> Dict[int, str]:
    return {
        0: "walking",
        1: "walking upstairs",
        2: "walking downstairs",
        3: "sitting",
        4: "standing",
        5: "lying down",
    }


def _compress_stairs(y: np.ndarray) -> np.ndarray:
    out = np.empty_like(y)
    out[y == 0] = 0
    out[(y == 1) | (y == 2)] = 1
    out[y == 3] = 2
    out[y == 4] = 3
    out[y == 5] = 4
    return out


def prepare_data(
    data_dir: Path,
    use_predefined_split: bool = True,
    test_size: float = 0.2,
    random_state: int = 42,
    include_total_acc: bool = False,
    merge_stairs: bool = False,
) -> HARDataBundle:
    root = download_uci_har(data_dir)
    _ = load_activity_labels(root)

    x_train_seq, signals = load_raw_sequences(root, "train", include_total_acc)
    x_test_seq, _ = load_raw_sequences(root, "test", include_total_acc)
    y_train = load_labels(root, "train")
    y_test = load_labels(root, "test")

    if merge_stairs:
        y_train = _compress_stairs(y_train)
        y_test = _compress_stairs(y_test)
        label_map = {
            0: "walking",
            1: "climbing stairs",
            2: "sitting",
            3: "standing",
            4: "lying down",
        }
    else:
        label_map = _requested_activity_profile()

    if use_predefined_split:
        return HARDataBundle(
            x_train_seq=x_train_seq,
            y_train=y_train,
            x_test_seq=x_test_seq,
            y_test=y_test,
            label_map=label_map,
            selected_signals=signals,
        )

    x_all = np.concatenate([x_train_seq, x_test_seq], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)
    x_train_seq, x_test_seq, y_train, y_test = train_test_split(
        x_all,
        y_all,
        test_size=test_size,
        random_state=random_state,
        stratify=y_all,
    )

    return HARDataBundle(
        x_train_seq=x_train_seq,
        y_train=y_train,
        x_test_seq=x_test_seq,
        y_test=y_test,
        label_map=label_map,
        selected_signals=signals,
    )
