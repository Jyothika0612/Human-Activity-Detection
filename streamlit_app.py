from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

sys.path.append(str((Path(__file__).resolve().parent / "src")))
from har.features import extract_statistical_features
from har.persistence import load_sklearn_model

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def run_command(command: list[str]) -> tuple[int, str]:
    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    output = (process.stdout or "") + "\n" + (process.stderr or "")
    return process.returncode, output.strip()


def load_training_summary() -> dict:
    path = REPORTS_DIR / "training_summary.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_comparison_df() -> pd.DataFrame:
    path = REPORTS_DIR / "model_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0)


def show_report_images() -> None:
    if not REPORTS_DIR.exists():
        st.info("No reports folder found yet. Run training first.")
        return

    image_files = sorted(
        [
            *REPORTS_DIR.glob("*_cm.png"),
            *REPORTS_DIR.glob("*training_curves.png"),
            *REPORTS_DIR.glob("*curves.png"),
        ]
    )
    if not image_files:
        st.info("No confusion matrix or curve images found yet.")
        return

    for image_path in image_files:
        st.image(str(image_path), caption=image_path.name, use_container_width=True)


def _parse_uploaded_window(uploaded_file, signal_names: list[str]) -> tuple[np.ndarray | None, str | None]:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        return None, f"Could not read CSV: {exc}"

    if df.empty:
        return None, "Uploaded CSV is empty."

    columns = [col.strip() for col in df.columns]
    df.columns = columns
    n_signals = len(signal_names)

    if all(signal in df.columns for signal in signal_names):
        values = df[signal_names].to_numpy(dtype=np.float32)
    else:
        numeric_df = df.select_dtypes(include=["number"])
        if numeric_df.shape[1] == n_signals:
            values = numeric_df.to_numpy(dtype=np.float32)
        elif numeric_df.shape[0] == n_signals:
            values = numeric_df.to_numpy(dtype=np.float32).T
        else:
            return (
                None,
                f"CSV must contain signal columns {signal_names} or exactly {n_signals} numeric columns.",
            )

    if values.shape[0] != 128:
        return None, f"Expected 128 time steps, got {values.shape[0]}."

    if values.shape[1] != n_signals:
        return None, f"Expected {n_signals} channels, got {values.shape[1]}."

    return values, None


def _predict_single_window(
    sequence_window: np.ndarray,
    model_path: Path,
    labels: list[str],
    signal_names: list[str],
) -> tuple[str, np.ndarray | None]:
    sequence_scaler = load_sklearn_model(MODELS_DIR / "sequence_scaler.joblib")

    if model_path.suffix == ".keras":
        model = tf.keras.models.load_model(model_path)
        scaled = sequence_scaler.transform(sequence_window.reshape(-1, sequence_window.shape[1])).reshape(
            1, sequence_window.shape[0], sequence_window.shape[1]
        )
        probabilities = model.predict(scaled, verbose=0)[0]
        predicted_idx = int(np.argmax(probabilities))
        return labels[predicted_idx], probabilities

    model = load_sklearn_model(model_path)
    feature_scaler = load_sklearn_model(MODELS_DIR / "feature_scaler.joblib")
    features, _ = extract_statistical_features(sequence_window[np.newaxis, :, :], signal_names)
    scaled_features = feature_scaler.transform(features)

    predicted_idx = int(model.predict(scaled_features)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_features)[0]

    return labels[predicted_idx], probabilities


def main() -> None:
    st.set_page_config(page_title="HAR Frontend", layout="wide")
    st.title("Human Activity Recognition (HAR) Frontend")
    st.caption("Run training/evaluation and inspect outputs from one UI.")

    tab_dashboard, tab_train, tab_eval, tab_predict, tab_artifacts = st.tabs(
        ["Dashboard", "Train", "Evaluate", "Predict", "Artifacts"]
    )

    with tab_dashboard:
        st.subheader("Latest Results")
        summary = load_training_summary()
        comparison = load_comparison_df()

        if summary:
            st.success(f"Best model: {summary.get('best_model', 'N/A')}")
            cols = st.columns(4)
            metric_rows = summary.get("metrics", {})
            if metric_rows:
                best_model = summary.get("best_model")
                best_metrics = metric_rows.get(best_model, {})
                cols[0].metric("Accuracy", f"{best_metrics.get('accuracy', 0):.4f}")
                cols[1].metric("Precision (macro)", f"{best_metrics.get('precision_macro', 0):.4f}")
                cols[2].metric("Recall (macro)", f"{best_metrics.get('recall_macro', 0):.4f}")
                cols[3].metric("F1 (macro)", f"{best_metrics.get('f1_macro', 0):.4f}")
        else:
            st.info("No training summary found yet.")

        st.subheader("Model Comparison")
        if comparison.empty:
            st.info("Run training to generate model_comparison.csv")
        else:
            st.dataframe(comparison, use_container_width=True)

        st.subheader("Plots")
        show_report_images()

    with tab_train:
        st.subheader("Run Training")
        split_mode = st.selectbox("Split mode", ["predefined", "stratified"], index=0)
        model_choices = ["all", "logreg", "rf", "svm", "lstm"]
        selected_models = st.multiselect("Models", model_choices, default=["all"])
        epochs = st.slider("LSTM epochs", min_value=5, max_value=80, value=30)
        batch_size = st.selectbox("Batch size", [32, 64, 128], index=1)
        include_total_acc = st.checkbox("Include total acceleration channels", value=False)

        if st.button("Start Training", type="primary"):
            if not selected_models:
                st.error("Select at least one model.")
            else:
                command = [
                    sys.executable,
                    "train_pipeline.py",
                    "--split-mode",
                    split_mode,
                    "--models",
                    *selected_models,
                    "--epochs",
                    str(epochs),
                    "--batch-size",
                    str(batch_size),
                ]
                if include_total_acc:
                    command.append("--include-total-acc")

                with st.spinner("Training in progress..."):
                    code, output = run_command(command)
                if code == 0:
                    st.success("Training completed successfully.")
                else:
                    st.error(f"Training failed (exit code {code}).")
                st.text_area("Training Logs", output, height=300)

    with tab_eval:
        st.subheader("Run Evaluation")
        eval_split_mode = st.selectbox("Eval split mode", ["predefined", "stratified"], index=0)

        if st.button("Start Evaluation", type="primary"):
            command = [
                sys.executable,
                "evaluate_pipeline.py",
                "--split-mode",
                eval_split_mode,
            ]
            with st.spinner("Evaluation in progress..."):
                code, output = run_command(command)
            if code == 0:
                st.success("Evaluation completed successfully.")
            else:
                st.error(f"Evaluation failed (exit code {code}).")
            st.text_area("Evaluation Logs", output, height=260)

        st.subheader("Current Comparison Table")
        comparison = load_comparison_df()
        if comparison.empty:
            st.info("No comparison table yet.")
        else:
            st.dataframe(comparison, use_container_width=True)

    with tab_predict:
        st.subheader("Single Window Prediction")
        summary = load_training_summary()
        labels = summary.get("labels", [])
        signal_names = summary.get(
            "signals",
            ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"],
        )

        if not labels:
            st.info("No `training_summary.json` found. Train once before using prediction.")
        else:
            st.write("Upload one CSV window with 128 rows and 6 signal columns.")
            st.caption(f"Expected signals: {', '.join(signal_names)}")

            available_models = sorted(
                [path for path in MODELS_DIR.glob("*.joblib") if path.name not in {"feature_scaler.joblib", "sequence_scaler.joblib"}]
                + [path for path in MODELS_DIR.glob("*.keras")]
            )

            if not available_models:
                st.info("No trained model found in `models/`. Train first.")
            else:
                model_path_map = {path.name: path for path in available_models}
                selected_model_name = st.selectbox("Model", list(model_path_map.keys()))
                uploaded_file = st.file_uploader("Upload CSV window", type=["csv"])

                if st.button("Predict Activity", type="primary"):
                    if uploaded_file is None:
                        st.error("Please upload a CSV file.")
                    else:
                        window, error = _parse_uploaded_window(uploaded_file, signal_names)
                        if error:
                            st.error(error)
                        else:
                            try:
                                predicted_label, probabilities = _predict_single_window(
                                    window,
                                    model_path_map[selected_model_name],
                                    labels,
                                    signal_names,
                                )
                                st.success(f"Predicted Activity: {predicted_label}")
                                if probabilities is not None and len(probabilities) == len(labels):
                                    prob_df = pd.DataFrame(
                                        {
                                            "activity": labels,
                                            "probability": probabilities,
                                        }
                                    ).sort_values("probability", ascending=False)
                                    st.dataframe(prob_df, use_container_width=True)
                            except Exception as exc:
                                st.error(f"Prediction failed: {exc}")

    with tab_artifacts:
        st.subheader("Saved Models")
        if MODELS_DIR.exists():
            model_files = sorted([p.name for p in MODELS_DIR.iterdir() if p.is_file()])
            if model_files:
                st.write("\n".join([f"- {name}" for name in model_files]))
            else:
                st.info("No model files saved yet.")
        else:
            st.info("No models directory found yet.")

        st.subheader("Saved Reports")
        if REPORTS_DIR.exists():
            report_files = sorted([p.name for p in REPORTS_DIR.iterdir() if p.is_file()])
            if report_files:
                st.write("\n".join([f"- {name}" for name in report_files]))
            else:
                st.info("No report files saved yet.")
        else:
            st.info("No reports directory found yet.")


if __name__ == "__main__":
    main()
