from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from har.data import prepare_data
from har.evaluate import compute_metrics, save_comparison_table, save_confusion_matrix, save_lstm_training_curves
from har.features import extract_statistical_features, scale_features, scale_sequences
from har.models import LSTMConfig, build_lstm, train_lstm_model
from har.persistence import load_json, load_sklearn_model, save_json, save_sklearn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Focused LSTM tuning experiment for HAR.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split-mode", choices=["predefined", "stratified"], default="predefined")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--units", nargs="+", type=int, default=[64, 128])
    return parser.parse_args()


def _time_predict(model, x):
    start = time.perf_counter()
    y_pred = model.predict(x)
    elapsed = time.perf_counter() - start
    return y_pred, elapsed


def main() -> None:
    args = parse_args()
    np.random.seed(args.random_state)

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

    labels_sorted = sorted(np.unique(bundle.y_train))
    label_names = [bundle.label_map.get(i, str(i)) for i in labels_sorted]

    x_train_feat, _ = extract_statistical_features(bundle.x_train_seq, bundle.selected_signals)
    x_test_feat, _ = extract_statistical_features(bundle.x_test_seq, bundle.selected_signals)
    x_train_feat_scaled, x_test_feat_scaled, feat_scaler = scale_features(x_train_feat, x_test_feat)
    x_train_seq_scaled, x_test_seq_scaled, seq_scaler = scale_sequences(bundle.x_train_seq, bundle.x_test_seq)

    save_sklearn_model(feat_scaler, args.model_dir / "feature_scaler.joblib")
    save_sklearn_model(seq_scaler, args.model_dir / "sequence_scaler.joblib")

    results = {}
    timing = {}
    confusion_recall = {}

    rf_model = RandomForestClassifier(
        n_estimators=300,
        random_state=args.random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf_train_start = time.perf_counter()
    rf_model.fit(x_train_feat_scaled, bundle.y_train)
    rf_train_seconds = time.perf_counter() - rf_train_start

    y_pred_rf, rf_infer_seconds = _time_predict(rf_model, x_test_feat_scaled)
    rf_metrics = compute_metrics(bundle.y_test, y_pred_rf)
    results["RandomForest"] = rf_metrics
    timing["RandomForest"] = {
        "train_seconds": rf_train_seconds,
        "inference_seconds_total": rf_infer_seconds,
        "inference_ms_per_sample": (rf_infer_seconds / len(bundle.y_test)) * 1000.0,
    }
    save_sklearn_model(rf_model, args.model_dir / "randomforest.joblib")
    save_confusion_matrix(
        bundle.y_test,
        y_pred_rf,
        label_names,
        "RandomForest Confusion Matrix (Tuning Run)",
        args.report_dir / "randomforest_cm_tuned_run.png",
    )

    rf_cm = np.zeros((len(label_names), len(label_names)), dtype=np.int64)
    for t, p in zip(bundle.y_test, y_pred_rf):
        rf_cm[t, p] += 1
    rf_recall = np.diag(rf_cm) / np.maximum(rf_cm.sum(axis=1), 1)
    confusion_recall["RandomForest"] = {label_names[i]: float(rf_recall[i]) for i in range(len(label_names))}

    x_train_lstm, x_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
        x_train_seq_scaled,
        bundle.y_train,
        test_size=0.2,
        random_state=args.random_state,
        stratify=bundle.y_train,
    )

    n_classes = len(np.unique(bundle.y_train))

    for units in args.units:
        model_name = f"LSTM_tuned_u{units}"
        config = LSTMConfig(
            units=units,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

        lstm_model = build_lstm((x_train_lstm.shape[1], x_train_lstm.shape[2]), n_classes, config)

        train_start = time.perf_counter()
        history = train_lstm_model(
            lstm_model,
            x_train_lstm,
            y_train_lstm,
            x_val_lstm,
            y_val_lstm,
            config,
        )
        train_seconds = time.perf_counter() - train_start

        infer_start = time.perf_counter()
        y_prob = lstm_model.predict(x_test_seq_scaled, verbose=0)
        infer_seconds = time.perf_counter() - infer_start

        y_pred = np.argmax(y_prob, axis=1)
        metrics = compute_metrics(bundle.y_test, y_pred)

        results[model_name] = metrics
        timing[model_name] = {
            "train_seconds": train_seconds,
            "inference_seconds_total": infer_seconds,
            "inference_ms_per_sample": (infer_seconds / len(bundle.y_test)) * 1000.0,
        }

        model_path = args.model_dir / f"lstm_tuned_u{units}.keras"
        lstm_model.save(model_path)

        save_confusion_matrix(
            bundle.y_test,
            y_pred,
            label_names,
            f"{model_name} Confusion Matrix",
            args.report_dir / f"lstm_tuned_u{units}_cm.png",
        )
        save_lstm_training_curves(history, args.report_dir / f"lstm_tuned_u{units}_curves.png")

        cm = np.zeros((len(label_names), len(label_names)), dtype=np.int64)
        for t, p in zip(bundle.y_test, y_pred):
            cm[t, p] += 1
        recall_per_class = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        confusion_recall[model_name] = {
            label_names[i]: float(recall_per_class[i]) for i in range(len(label_names))
        }

    comparison_df = save_comparison_table(results, args.report_dir)

    best_tuned_lstm_name = max(
        [name for name in results if name.startswith("LSTM_tuned_")],
        key=lambda name: results[name]["accuracy"],
    )
    best_tuned_lstm_acc = results[best_tuned_lstm_name]["accuracy"]

    baseline_summary_path = args.report_dir / "training_summary.json"
    baseline_best_accuracy = -1.0
    if baseline_summary_path.exists():
        baseline_summary = load_json(baseline_summary_path)
        baseline_best_name = baseline_summary.get("best_model", "")
        baseline_metrics = baseline_summary.get("metrics", {}).get(baseline_best_name, {})
        baseline_best_accuracy = float(baseline_metrics.get("accuracy", -1.0))
    else:
        baseline_summary = None

    best_tuned_model_path = args.model_dir / f"{best_tuned_lstm_name.lower()}.keras"
    improved = best_tuned_lstm_acc > baseline_best_accuracy
    if improved:
        shutil.copy2(best_tuned_model_path, args.model_dir / "best_model.keras")

    save_json(
        {
            "comparison": results,
            "timing": timing,
            "best_tuned_lstm": {
                "name": best_tuned_lstm_name,
                "accuracy": best_tuned_lstm_acc,
                "path": str(best_tuned_model_path),
            },
            "baseline_best_accuracy": baseline_best_accuracy,
            "improved_over_baseline": improved,
            "labels": label_names,
            "confusion_recall": confusion_recall,
            "config": {
                "units": args.units,
                "dropout": args.dropout,
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
            },
        },
        args.report_dir / "lstm_tuning_summary.json",
    )

    print("Focused LSTM tuning complete")
    print(comparison_df)
    print(f"Best tuned LSTM: {best_tuned_lstm_name} ({best_tuned_lstm_acc:.4f})")
    print(f"Improved over baseline best model: {improved}")


if __name__ == "__main__":
    main()
