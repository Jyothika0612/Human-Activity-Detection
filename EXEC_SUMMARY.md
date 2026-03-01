# Executive Summary — Human Activity Recognition (HAR)

## 1) Objective
Build a smartphone-sensor-based model to classify daily human activities:
- Walking
- Sitting
- Standing
- Jogging (proxy)
- Climbing stairs
- Lying down

## 2) Dataset and Approach
- Dataset: UCI HAR (accelerometer + gyroscope time windows)
- Pipeline includes:
  - Signal normalization
  - Statistical feature extraction for classical ML
  - Raw sequence modeling for LSTM
- Models evaluated: Logistic Regression, Random Forest, SVM, LSTM

## 3) Final Performance (Predefined UCI split)
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| **Random Forest** | **0.8235** | **0.8233** |
| SVM | 0.7665 | 0.7689 |
| Logistic Regression | 0.7584 | 0.7609 |
| LSTM | 0.6339 | 0.5840 |

## 4) Key Result
- **Best model: Random Forest**
- Saved as: `models/best_model.joblib`
- Why it wins: strongest overall class balance and highest aggregate metrics.

## 5) Practical Insights
- Classical models outperform the tested LSTM setup on this dataset split.
- LSTM shows weaker posture-class separation (especially seated/lying distinctions in tuning experiments).
- Current best trade-off for accuracy + speed + simplicity is Random Forest.

## 6) Time/Cost Trade-off (Observed)
- Random Forest: very fast training/inference on CPU.
- LSTM variants: significantly slower training and slower inference per sample.
- Recommendation: deploy Random Forest for MVP/production baseline.

## 7) Risks and Mitigations
- Risk: proxy mapping for jogging (dataset has no explicit jogging label).
  - Mitigation: document proxy clearly; collect real jogging-labeled data for phase 2.
- Risk: potential domain shift across device/users.
  - Mitigation: collect target-environment data and re-validate.

## 8) Recommended Next Steps
1. Deploy Random Forest baseline and monitor real-world confusion patterns.
2. Add targeted data for weak classes (especially posture transitions).
3. Re-run LSTM with richer signal engineering (frequency-domain + class-balancing strategy).
4. Add cross-validation and confidence calibration before final rollout.

## 9) Reproducibility
- Train: `& ".\\.venv\\Scripts\\python.exe" train_pipeline.py --split-mode predefined --models all --epochs 30 --batch-size 64`
- Evaluate: `& ".\\.venv\\Scripts\\python.exe" evaluate_pipeline.py --split-mode predefined`
- Detailed metrics: `reports/model_comparison.csv` and `reports/training_summary.json`
