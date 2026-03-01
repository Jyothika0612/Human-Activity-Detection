from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from har.data import prepare_data
from har.evaluate import compute_metrics, save_comparison_table, save_confusion_matrix, save_lstm_training_curves
from har.features import extract_statistical_features
from har.models import LSTMConfig, build_lstm, train_lstm_model
from har.persistence import load_json, load_sklearn_model, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Posture-focused LSTM tuning run.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split-mode", choices=["predefined", "stratified"], default="predefined")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--units", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sitting-boost", type=float, default=1.8)
    parser.add_argument("--lying-boost", type=float, default=1.8)
    return parser.parse_args()


def _time_lstm_predict(model: tf.keras.Model, x: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    probs = model.predict(x, verbose=0)
    elapsed = time.perf_counter() - start
    return np.argmax(probs, axis=1), elapsed


def main() -> None:
    args = parse_args()
    np.random.seed(args.random_state)
    tf.random.set_seed(args.random_state)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    bundle = prepare_data(
        data_dir=args.data_dir,
        use_predefined_split=args.split_mode == "predefined",
        test_size=args.test_size,
        random_state=args.random_state,
        include_total_acc=False,
        merge_stairs=False,
    )

    x_train_feat, _ = extract_statistical_features(bundle.x_train_seq, bundle.selected_signals)
    x_test_feat, _ = extract_statistical_features(bundle.x_test_seq, bundle.selected_signals)

    feature_scaler = load_sklearn_model(args.model_dir / "feature_scaler.joblib")
    sequence_scaler = load_sklearn_model(args.model_dir / "sequence_scaler.joblib")

    x_test_feat_scaled = feature_scaler.transform(x_test_feat)

    n_train, t_steps, n_channels = bundle.x_train_seq.shape
    n_test = bundle.x_test_seq.shape[0]
    x_train_seq_scaled = sequence_scaler.transform(bundle.x_train_seq.reshape(-1, n_channels)).reshape(
        n_train, t_steps, n_channels
    )
    x_test_seq_scaled = sequence_scaler.transform(bundle.x_test_seq.reshape(-1, n_channels)).reshape(
        n_test, t_steps, n_channels
    )

    rf_model = load_sklearn_model(args.model_dir / "randomforest.joblib")
    rf_pred_start = time.perf_counter()
    y_pred_rf = rf_model.predict(x_test_feat_scaled)
    rf_infer_seconds = time.perf_counter() - rf_pred_start

    results = {
        "RandomForest": compute_metrics(bundle.y_test, y_pred_rf)
    }

    labels_sorted = sorted(np.unique(bundle.y_train))
    label_names = [bundle.label_map.get(i, str(i)) for i in labels_sorted]

    save_confusion_matrix(
        bundle.y_test,
        y_pred_rf,
        label_names,
        "RandomForest Confusion Matrix (Posture Run)",
        args.report_dir / "randomforest_cm_posture_run.png",
    )

    x_train_lstm, x_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
        x_train_seq_scaled,
        bundle.y_train,
        test_size=0.2,
        random_state=args.random_state,
        stratify=bundle.y_train,
    )

    unique_classes = np.unique(y_train_lstm)
    base_weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_train_lstm,
    )
    class_weight = {int(c): float(w) for c, w in zip(unique_classes, base_weights)}

    label_to_idx = {name: idx for idx, name in bundle.label_map.items()}
    sitting_idx = label_to_idx.get("sitting")
    lying_idx = label_to_idx.get("lying down")
    if sitting_idx is not None:
        class_weight[sitting_idx] = class_weight.get(sitting_idx, 1.0) * args.sitting_boost
    if lying_idx is not None:
        class_weight[lying_idx] = class_weight.get(lying_idx, 1.0) * args.lying_boost

    n_classes = len(np.unique(bundle.y_train))
    cfg = LSTMConfig(
        units=args.units,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    model = build_lstm((x_train_lstm.shape[1], x_train_lstm.shape[2]), n_classes, cfg)

    train_start = time.perf_counter()
    history = train_lstm_model(
        model,
        x_train_lstm,
        y_train_lstm,
        x_val_lstm,
        y_val_lstm,
        cfg,
        class_weight=class_weight,
    )
    train_seconds = time.perf_counter() - train_start

    y_pred_lstm, lstm_infer_seconds = _time_lstm_predict(model, x_test_seq_scaled)
    model_name = f"LSTM_posture_u{args.units}"
    results[model_name] = compute_metrics(bundle.y_test, y_pred_lstm)

    tuned_model_path = args.model_dir / f"{model_name.lower()}.keras"
    model.save(tuned_model_path)

    save_confusion_matrix(
        bundle.y_test,
        y_pred_lstm,
        label_names,
        f"{model_name} Confusion Matrix",
        args.report_dir / f"{model_name.lower()}_cm.png",
    )
    save_lstm_training_curves(history, args.report_dir / f"{model_name.lower()}_curves.png")

    comparison = save_comparison_table(results, args.report_dir)

    baseline_summary = load_json(args.report_dir / "training_summary.json")
    baseline_best_name = baseline_summary.get("best_model", "")
    baseline_best_accuracy = float(
        baseline_summary.get("metrics", {}).get(baseline_best_name, {}).get("accuracy", -1.0)
    )

    improved = results[model_name]["accuracy"] > baseline_best_accuracy
    if improved:
        shutil.copy2(tuned_model_path, args.model_dir / "best_model.keras")

    save_json(
        {
            "comparison": results,
            "timing": {
                "RandomForest": {
                    "inference_seconds_total": rf_infer_seconds,
                    "inference_ms_per_sample": (rf_infer_seconds / len(bundle.y_test)) * 1000.0,
                },
                model_name: {
                    "train_seconds": train_seconds,
                    "inference_seconds_total": lstm_infer_seconds,
                    "inference_ms_per_sample": (lstm_infer_seconds / len(bundle.y_test)) * 1000.0,
                },
            },
            "class_weight": class_weight,
            "improved_over_baseline": improved,
            "baseline_best_accuracy": baseline_best_accuracy,
            "labels": label_names,
            "config": {
                "units": args.units,
                "dropout": args.dropout,
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "sitting_boost": args.sitting_boost,
                "lying_boost": args.lying_boost,
            },
        },
        args.report_dir / "lstm_posture_tuning_summary.json",
    )

    print("Posture-focused LSTM experiment complete")
    print(comparison)
    print(f"Improved over baseline best: {improved}")


if __name__ == "__main__":
    main()
