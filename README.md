# Human Activity Recognition (HAR) using Smartphone Sensors

This project builds a modular HAR pipeline using the **UCI HAR dataset** and trains:
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- LSTM (sequence model)

It supports two data modes:
1. **Feature-based ML**: statistical features (mean, std, min, max, energy)
2. **Raw-sequence DL**: normalized time-series windows for LSTM

---

## 1) Dataset

### UCI HAR source
- Dataset: *Human Activity Recognition Using Smartphones* (UCI repository)
- Loaded automatically from UCI on first run.

### Dataset structure (inside `data/UCI HAR Dataset`)
- `train/` and `test/` predefined split files
- `train/Inertial Signals/` and `test/Inertial Signals/` contain raw segmented windows
  - `body_acc_[x|y|z]_{train|test}.txt`
  - `body_gyro_[x|y|z]_{train|test}.txt`
  - optionally `total_acc_[x|y|z]_{train|test}.txt`
- `y_train.txt`, `y_test.txt` labels
- each sample is a window of **128 time steps**

### Train-test split handling
- `--split-mode predefined` (default): uses official UCI split
- `--split-mode stratified`: combines full dataset and creates a new stratified split

---

## 2) Activity mapping note

UCI HAR activities are:
- walking
- walking upstairs
- walking downstairs
- sitting
- standing
- lying

Your requested label set includes **jogging** and **climbing stairs**.
Since UCI HAR has no explicit jogging class, this project maps:
- `walking upstairs -> climbing stairs`
- `walking downstairs -> jogging (proxy)`

This keeps 6 classes while staying compatible with UCI HAR.

---

## 3) Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 4) Train pipeline

```bash
python train_pipeline.py --split-mode predefined --models all --epochs 30 --batch-size 64
```

Useful options:
- `--split-mode predefined|stratified`
- `--models all|logreg rf svm lstm`
- `--include-total-acc` (adds total acceleration channels)
- `--test-size 0.2` (only for stratified mode)

### Outputs
- Saved models: `models/`
  - `logisticregression.joblib`
  - `randomforest.joblib`
  - `svm.joblib`
  - `lstm.keras`
  - `best_model.joblib` or `best_model.keras`
- Reports: `reports/`
  - `model_comparison.csv`
  - `model_comparison.md`
  - confusion matrices (`*_cm.png`)
  - `lstm_training_curves.png`
  - `training_summary.json`

---

## 5) Evaluation pipeline (separate)

Re-evaluates already saved models on the selected test split.

```bash
python evaluate_pipeline.py --split-mode predefined
```

---

## 5.1) Frontend UI (Streamlit)

Run a browser-based frontend to train/evaluate and view outputs:

```bash
streamlit run streamlit_app.py
```

What you can do in the UI:
- Start training with split/model/epoch settings
- Start evaluation on saved models
- Predict activity from one uploaded CSV sensor window
- View model comparison table and key metrics
- View confusion matrices and LSTM training curves
- Browse saved model/report artifacts

Sample files for prediction tab:
- `examples/sample_window_template.csv` (blank 128x6 template)
- `examples/sample_window_from_uci.csv` (real UCI sample)
- `examples/sample_window_from_uci_label.txt` (ground-truth label for that sample)

---

## 6) Model architecture (LSTM)

Input shape: `(time_steps=128, channels=6 or 9)`

Architecture:
1. LSTM(64, return_sequences=True)
2. Dropout(0.3)
3. LSTM(32)
4. Dropout(0.3)
5. Dense(64, relu)
6. Dense(num_classes, softmax)

Loss: sparse categorical cross-entropy
Optimizer: Adam
Callbacks: EarlyStopping + ReduceLROnPlateau

---

## 7) Overfitting discussion

Potential overfitting signs:
- training accuracy keeps rising while validation accuracy plateaus/drops
- widening train-vs-validation loss gap

Mitigations used:
- feature scaling (for stable training)
- LSTM dropout layers
- early stopping (restores best validation weights)
- learning-rate reduction on plateau
- held-out validation split during LSTM training

Extra mitigations you can add:
- stronger regularization (L2)
- smaller LSTM units
- data augmentation on inertial signals
- cross-validation for classical models

---

## 8) Time complexity comparison (high level)

Let:
- `N` = number of training samples
- `D` = number of engineered features
- `T` = time steps (128)
- `C` = channels
- `M` = trees in Random Forest
- `S` = support vectors
- `E` = LSTM epochs
- `H` = hidden units

Approximate training complexity:
- Logistic Regression: \(O(N \cdot D \cdot I)\) where `I` is optimizer iterations
- Random Forest: \(O(M \cdot N \cdot D \cdot \log N)\)
- SVM (RBF): between \(O(N^2 \cdot D)\) and \(O(N^3)\) depending on solver/data
- LSTM: \(O(E \cdot N \cdot T \cdot (H^2 + H \cdot C))\)

Practical trade-off:
- fastest to train: Logistic Regression
- strong tabular baseline: Random Forest
- often high accuracy but slower on large N: SVM (RBF)
- highest sequence capacity but most compute-heavy: LSTM

---

## 9) Project structure

```
Human_activity_detection/
├─ train_pipeline.py
├─ evaluate_pipeline.py
├─ requirements.txt
├─ README.md
├─ src/har/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data.py
│  ├─ features.py
│  ├─ models.py
│  ├─ evaluate.py
│  └─ persistence.py
├─ data/
├─ models/
└─ reports/
```

---

## 10) Final analysis (focused LSTM tuning run)

Focused experiment config:
- LSTM units: 64 and 128
- Dropout: 0.3
- Learning rate: 0.0005
- EarlyStopping enabled
- Max epochs: 40

### Accuracy comparison (tuned run)
- RandomForest: **0.8235**
- LSTM (64 units): **0.6250**
- LSTM (128 units): **0.6573**

Result: the tuned LSTM improved vs the earlier LSTM baseline, but **did not beat RandomForest** on this dataset split. Therefore, the best model remains `models/best_model.joblib` (RandomForest).

### Overfitting / underfitting behavior
- `LSTM(64)` shows **underfitting**: it learns motion-heavy classes but fails badly on posture separation (very low recall for `sitting` and `standing`).
- `LSTM(128)` improves capacity and overall accuracy, but still exhibits **class-imbalance-style fitting**: it favors dynamic classes (`walking`, stairs/jogging proxy) and struggles on `sitting` and partly `lying down`.
- Validation loss plateaus and learning rate reduces multiple times, indicating optimization saturation rather than clear late-epoch overfitting.

### Confusion matrix differences (RandomForest vs tuned LSTM)
- RandomForest provides balanced per-class recalls (roughly 0.76–0.87 across all six classes).
- Tuned LSTM models are less balanced:
  - high recall on dynamic classes (`walking`, `climbing stairs`, jogging proxy)
  - unstable posture discrimination (`sitting`, `lying down`, and in smaller model `standing`)
- Practical implication: for robust all-activity HAR, RandomForest is currently more reliable than the tuned LSTM variants.

### Training time vs inference time trade-offs (measured)
- RandomForest:
  - train time: ~3.79 s
  - inference: ~0.146 ms/sample
- LSTM (64 units):
  - train time: ~696.52 s
  - inference: ~2.27 ms/sample
- LSTM (128 units):
  - train time: ~10150.66 s
  - inference: ~2.17 ms/sample

Interpretation:
- **Training cost:** LSTM is orders of magnitude more expensive than RandomForest.
- **Inference cost:** LSTM is still ~15x slower per sample than RandomForest on this environment.
- **Accuracy-cost trade-off:** current best operating point is RandomForest unless sequence modeling gains are improved with stronger tuning and/or richer preprocessing.
