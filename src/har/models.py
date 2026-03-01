from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout


@dataclass
class LSTMConfig:
    units: int = 64
    dropout: float = 0.3
    learning_rate: float = 1e-3
    epochs: int = 30
    batch_size: int = 64


def build_classical_models(random_state: int = 42) -> Dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "SVM": SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=random_state),
    }


def build_lstm(input_shape: Tuple[int, int], n_classes: int, config: LSTMConfig) -> tf.keras.Model:
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(config.units, return_sequences=True),
            Dropout(config.dropout),
            LSTM(config.units // 2),
            Dropout(config.dropout),
            Dense(64, activation="relu"),
            Dense(n_classes, activation="softmax"),
        ]
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_lstm_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: LSTMConfig,
    class_weight: dict[int, float] | None = None,
):
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )
    return history
