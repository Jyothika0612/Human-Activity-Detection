# HAR Project Results (Shareable Summary)

## Project
Human Activity Recognition (HAR) using UCI smartphone sensor dataset.

## Final Model Comparison (Predefined UCI split)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|---:|
| RandomForest | 0.8235 | 0.8287 | 0.8213 | 0.8233 |
| SVM | 0.7665 | 0.7792 | 0.7695 | 0.7689 |
| LogisticRegression | 0.7584 | 0.7684 | 0.7591 | 0.7609 |
| LSTM | 0.6339 | 0.6084 | 0.6472 | 0.5840 |

## Best Model
- Name: **RandomForest**
- Saved artifact: `models/best_model.joblib`

## Label Set Used
- walking
- climbing stairs
- jogging (proxy: walking downstairs)
- sitting
- standing
- lying down

## Repro Commands
1. Install dependencies:
   - `& ".\\.venv\\Scripts\\python.exe" -m pip install -r requirements.txt`
2. Train all models:
   - `& ".\\.venv\\Scripts\\python.exe" train_pipeline.py --split-mode predefined --models all --epochs 30 --batch-size 64`
3. Re-evaluate saved models:
   - `& ".\\.venv\\Scripts\\python.exe" evaluate_pipeline.py --split-mode predefined`

## Reports and Artifacts
- Comparison table: `reports/model_comparison.csv`
- Training summary: `reports/training_summary.json`
- Confusion matrices and LSTM curves: `reports/`
- Saved models: `models/`
