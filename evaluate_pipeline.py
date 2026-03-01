from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from har.data import prepare_data
from har.evaluate import compute_metrics, save_comparison_table, save_confusion_matrix
from har.features import extract_statistical_features
from har.persistence import load_json, load_sklearn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved HAR models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split-mode", choices=["predefined", "stratified"], default="predefined")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--include-total-acc", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    bundle = prepare_data(
        data_dir=args.data_dir,
        use_predefined_split=args.split_mode == "predefined",
        test_size=args.test_size,
        random_state=args.random_state,
        include_total_acc=args.include_total_acc,
        merge_stairs=False,
    )

    summary_path = args.report_dir / "training_summary.json"
    summary = load_json(summary_path)

    x_test_feat, _ = extract_statistical_features(bundle.x_test_seq, bundle.selected_signals)

    feat_scaler = load_sklearn_model(args.model_dir / "feature_scaler.joblib")
    seq_scaler = load_sklearn_model(args.model_dir / "sequence_scaler.joblib")

    x_test_feat_scaled = feat_scaler.transform(x_test_feat)

    n_test, t_steps, n_channels = bundle.x_test_seq.shape
    x_test_2d = bundle.x_test_seq.reshape(-1, n_channels)
    x_test_seq_scaled = seq_scaler.transform(x_test_2d).reshape(n_test, t_steps, n_channels)

    labels = summary["labels"]
    results = {}

    for model_name in ["logisticregression", "randomforest", "svm"]:
        model_path = args.model_dir / f"{model_name}.joblib"
        if model_path.exists():
            model = load_sklearn_model(model_path)
            y_pred = model.predict(x_test_feat_scaled)
            pretty_name = {
                "logisticregression": "LogisticRegression",
                "randomforest": "RandomForest",
                "svm": "SVM",
            }[model_name]
            results[pretty_name] = compute_metrics(bundle.y_test, y_pred)
            save_confusion_matrix(
                bundle.y_test,
                y_pred,
                labels,
                f"{pretty_name} Confusion Matrix (Re-eval)",
                args.report_dir / f"{model_name}_cm_reeval.png",
            )

    lstm_path = args.model_dir / "lstm.keras"
    if lstm_path.exists():
        lstm_model = tf.keras.models.load_model(lstm_path)
        y_pred_lstm = np.argmax(lstm_model.predict(x_test_seq_scaled, verbose=0), axis=1)
        results["LSTM"] = compute_metrics(bundle.y_test, y_pred_lstm)
        save_confusion_matrix(
            bundle.y_test,
            y_pred_lstm,
            labels,
            "LSTM Confusion Matrix (Re-eval)",
            args.report_dir / "lstm_cm_reeval.png",
        )

    comparison = save_comparison_table(results, args.report_dir)
    print("Re-evaluation complete")
    print(comparison)


if __name__ == "__main__":
    main()
