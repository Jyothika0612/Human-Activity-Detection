from __future__ import annotations

import argparse
import sys
import shutil
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from har.config import HARConfig
from har.data import prepare_data
from har.evaluate import (
    compute_metrics,
    save_comparison_table,
    save_confusion_matrix,
    save_lstm_training_curves,
)
from har.features import extract_statistical_features, scale_features, scale_sequences
from har.models import LSTMConfig, build_classical_models, build_lstm, train_lstm_model
from har.persistence import save_json, save_sklearn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HAR models (classical + LSTM).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--split-mode",
        choices=["predefined", "stratified"],
        default="predefined",
        help="Use UCI predefined split or perform a new stratified split.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--include-total-acc", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "logreg", "rf", "svm", "lstm"],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = HARConfig(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        random_state=args.random_state,
        test_size=args.test_size,
        use_predefined_split=args.split_mode == "predefined",
        include_total_acc=args.include_total_acc,
        lstm_epochs=args.epochs,
        lstm_batch_size=args.batch_size,
    )
    config.ensure_dirs()

    bundle = prepare_data(
        data_dir=config.data_dir,
        use_predefined_split=config.use_predefined_split,
        test_size=config.test_size,
        random_state=config.random_state,
        include_total_acc=config.include_total_acc,
        merge_stairs=config.merge_stairs,
    )

    x_train_feat, feature_names = extract_statistical_features(bundle.x_train_seq, bundle.selected_signals)
    x_test_feat, _ = extract_statistical_features(bundle.x_test_seq, bundle.selected_signals)
    x_train_feat_scaled, x_test_feat_scaled, feat_scaler = scale_features(x_train_feat, x_test_feat)
    x_train_seq_scaled, x_test_seq_scaled, seq_scaler = scale_sequences(bundle.x_train_seq, bundle.x_test_seq)

    save_sklearn_model(feat_scaler, config.model_dir / "feature_scaler.joblib")
    save_sklearn_model(seq_scaler, config.model_dir / "sequence_scaler.joblib")

    labels_sorted = sorted(np.unique(bundle.y_train))
    label_names = [bundle.label_map.get(i, str(i)) for i in labels_sorted]

    selected_models = set(args.models)
    run_all = "all" in selected_models
    metrics_summary = {}

    if run_all or "logreg" in selected_models or "rf" in selected_models or "svm" in selected_models:
        classical = build_classical_models(random_state=config.random_state)
        for key, model in classical.items():
            short = {"LogisticRegression": "logreg", "RandomForest": "rf", "SVM": "svm"}[key]
            if not (run_all or short in selected_models):
                continue
            model.fit(x_train_feat_scaled, bundle.y_train)
            y_pred = model.predict(x_test_feat_scaled)
            metrics = compute_metrics(bundle.y_test, y_pred)
            metrics_summary[key] = metrics

            save_sklearn_model(model, config.model_dir / f"{key.lower()}.joblib")
            save_confusion_matrix(
                bundle.y_test,
                y_pred,
                label_names,
                f"{key} Confusion Matrix",
                config.report_dir / f"{key.lower()}_cm.png",
            )

    if run_all or "lstm" in selected_models:
        x_train_lstm, x_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
            x_train_seq_scaled,
            bundle.y_train,
            test_size=0.2,
            random_state=config.random_state,
            stratify=bundle.y_train,
        )

        n_classes = len(np.unique(bundle.y_train))
        lstm_cfg = LSTMConfig(
            units=config.lstm_units,
            dropout=config.lstm_dropout,
            learning_rate=config.lstm_learning_rate,
            epochs=config.lstm_epochs,
            batch_size=config.lstm_batch_size,
        )

        lstm_model = build_lstm((x_train_lstm.shape[1], x_train_lstm.shape[2]), n_classes, lstm_cfg)
        history = train_lstm_model(lstm_model, x_train_lstm, y_train_lstm, x_val_lstm, y_val_lstm, lstm_cfg)

        y_prob = lstm_model.predict(x_test_seq_scaled, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)
        metrics = compute_metrics(bundle.y_test, y_pred)
        metrics_summary["LSTM"] = metrics

        lstm_model.save(config.model_dir / "lstm.keras")
        save_confusion_matrix(
            bundle.y_test,
            y_pred,
            label_names,
            "LSTM Confusion Matrix",
            config.report_dir / "lstm_cm.png",
        )
        save_lstm_training_curves(history, config.report_dir / "lstm_training_curves.png")

    comparison_df = save_comparison_table(metrics_summary, config.report_dir)

    best_model_name = comparison_df.index[0]
    best_model_source = {
        "LogisticRegression": config.model_dir / "logisticregression.joblib",
        "RandomForest": config.model_dir / "randomforest.joblib",
        "SVM": config.model_dir / "svm.joblib",
        "LSTM": config.model_dir / "lstm.keras",
    }[best_model_name]
    best_model_target = config.model_dir / (
        "best_model.keras" if best_model_source.suffix == ".keras" else "best_model.joblib"
    )
    shutil.copy2(best_model_source, best_model_target)

    save_json(
        {
            "best_model": best_model_name,
            "best_model_path": str(best_model_target),
            "metrics": metrics_summary,
            "available_models": list(metrics_summary.keys()),
            "feature_names": feature_names,
            "labels": label_names,
            "signals": bundle.selected_signals,
            "split_mode": args.split_mode,
        },
        config.report_dir / "training_summary.json",
    )

    print("Training complete.")
    print(comparison_df)
    print(f"Best model saved: {best_model_name}")


if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)
    main()
