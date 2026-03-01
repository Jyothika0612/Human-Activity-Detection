# PPT Preparation — Human Activity Recognition (HAR)

Use this as a direct script to build your PowerPoint.
Suggested duration: **8–12 minutes**.

---

## Slide 1 — Title
**Title:** Human Activity Recognition Using Smartphone Sensors  
**Subtitle:** Comparative study of ML and LSTM on UCI HAR Dataset

**Say:**
- This project classifies human activities from smartphone accelerometer and gyroscope signals.
- We compared classical ML models and an LSTM sequence model.
- Main goal: identify the best model for practical deployment.

---

## Slide 2 — Problem Statement
**Title:** Why HAR matters

**Put on slide:**
- Input: wearable/phone inertial signals
- Output classes: walking, climbing stairs, jogging (proxy), sitting, standing, lying down
- Use cases: fitness tracking, elder-care monitoring, health apps

**Say:**
- HAR is important for context-aware systems and health analytics.
- Accurate activity recognition enables better digital health insights and safer monitoring.

---

## Slide 3 — Dataset and Label Mapping
**Title:** Dataset and class definition

**Put on slide:**
- Dataset: UCI HAR (window length = 128 time steps)
- Sensors: body acceleration + gyroscope
- Official UCI split used for fair comparison
- Label mapping note:
  - walking upstairs → climbing stairs
  - walking downstairs → jogging (proxy)

**Say:**
- The original dataset does not include explicit jogging.
- So a proxy label is used and clearly documented as a project limitation.

---

## Slide 4 — Pipeline Architecture
**Title:** End-to-end pipeline

**Put on slide:**
- Data loading and preprocessing
- Two modeling paths:
  - Feature-based ML (LogReg, RF, SVM)
  - Raw-sequence DL (LSTM)
- Training, evaluation, persistence, reporting

**Say:**
- Classical ML uses engineered statistical features.
- LSTM consumes temporal sequences directly.
- Both are evaluated on the same test split.

---

## Slide 5 — Models Compared
**Title:** Candidate models

**Put on slide:**
- Logistic Regression (baseline)
- Random Forest (ensemble)
- SVM (nonlinear margin)
- LSTM (temporal deep learning)

**Say:**
- This set gives a balanced benchmark: simple baseline, strong classical methods, and deep sequence model.

---

## Slide 6 — Main Results (Core Slide)
**Title:** Final performance (predefined UCI split)

**Put this table on slide:**

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|---:|
| RandomForest | **0.8235** | **0.8287** | **0.8213** | **0.8233** |
| SVM | 0.7665 | 0.7792 | 0.7695 | 0.7689 |
| LogisticRegression | 0.7584 | 0.7684 | 0.7591 | 0.7609 |
| LSTM | 0.6339 | 0.6084 | 0.6472 | 0.5840 |

**Say:**
- Random Forest is the clear best performer on this split.
- It wins both in accuracy and macro-F1, indicating better class balance.

---

## Slide 7 — Error Analysis and Confusion Patterns
**Title:** What mistakes each model makes

**Put on slide (images):**
- `reports/randomforest_cm_reeval.png`
- `reports/lstm_cm_reeval.png`

**Say:**
- Random Forest shows stronger balanced recognition across classes.
- LSTM struggles more with posture-related classes, especially sitting/standing separation.
- This explains the lower macro-F1 for LSTM.

---

## Slide 8 — Compute and Deployment Trade-offs
**Title:** Accuracy vs speed trade-off

**Put on slide:**
- Random Forest:
  - Train time ~3.79 s
  - Inference ~0.146 ms/sample
- Tuned LSTM (64/128):
  - Train ~696.52 s / ~10150.66 s
  - Inference ~2.27 / ~2.17 ms/sample

**Say:**
- LSTM is much more expensive in training and still slower at inference.
- For current quality and cost, Random Forest is best for production baseline.

---

## Slide 9 — Final Recommendation
**Title:** Decision and deployment path

**Put on slide:**
- Selected model: **RandomForest**
- Artifact: `models/best_model.joblib`
- Why: best overall quality + fastest practical runtime
- Deployment path: model serving + monitoring + data feedback loop

**Say:**
- We choose Random Forest as the MVP model.
- This choice optimizes reliability, speed, and implementation simplicity.

---

## Slide 10 — Limitations and Next Steps
**Title:** Future improvements

**Put on slide:**
- Collect true jogging-labeled data (remove proxy dependency)
- Add class balancing for sequence models
- Explore richer sequence features (frequency-domain / hybrid models)
- Validate on device- and user-shifted data

**Say:**
- Current results are strong for a baseline system.
- Next iteration focuses on better generalization and sequence-model uplift.

---

## Q&A Backup Slides (Optional)

### Backup A — Reproducibility
- Train:
  - `& ".\\.venv\\Scripts\\python.exe" train_pipeline.py --split-mode predefined --models all --epochs 30 --batch-size 64`
- Evaluate:
  - `& ".\\.venv\\Scripts\\python.exe" evaluate_pipeline.py --split-mode predefined`

### Backup B — Code Structure
- `src/har/data.py` — loading/preprocessing
- `src/har/features.py` — feature engineering
- `src/har/models.py` — model definitions/training
- `src/har/evaluate.py` — evaluation and metrics
- `streamlit_app.py` — interactive demo UI

### Backup C — Key Files to show in demo
- `reports/model_comparison.md`
- `reports/lstm_training_curves.png`
- `reports/randomforest_cm_reeval.png`
- `reports/lstm_cm_reeval.png`

---

## 30-Second Opening Script
"Good morning/afternoon. I’m presenting a Human Activity Recognition system built from smartphone inertial sensor data using the UCI HAR dataset. I compared Logistic Regression, Random Forest, SVM, and LSTM under the same evaluation setup. The key outcome is that Random Forest achieved the best overall performance with the best balance across classes and much lower compute cost than LSTM. I’ll walk through the pipeline, results, and deployment recommendation."

## 20-Second Closing Script
"To conclude, Random Forest is our best current model for practical deployment, balancing accuracy, robustness, and speed. The next milestone is improving sequence-model performance with better class balancing and richer labeled data, especially for jogging and posture transitions. Thank you, and I’m happy to take questions."