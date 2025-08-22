# Random Forest Image Classification (CSV-based)

This project trains a **Random Forest** classifier on **image data stored in a CSV**, where each row is one image
(flattened pixel values) and one `label` column.

It includes:
- `src/train.py` — trains a model from a CSV (with train/val/test split), saves metrics & artifacts
- `src/predict.py` — runs predictions using a saved model on a CSV (or a single sample row)
- `src/utils.py` — helper functions (confusion matrix plotting)
- `data/digits.csv` — sample dataset exported from scikit-learn Digits (8×8 grayscale), ready to run
- `requirements.txt` — dependencies

## CSV Format

Expected CSV format:
```
label,p0,p1,p2,...,pN
7,0,0,12,...,255
2,0,34,89,...,0
```
- `label` is the class (int or string).
- Remaining columns are flattened pixel intensities (0–255).

## Quickstart

1. **Create & activate a virtualenv (recommended)**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Train on the sample dataset**
```bash
python src/train.py --csv data/digits.csv --out artifacts --test-size 0.2 --val-size 0.1 --n-estimators 300
```
Artifacts saved to `artifacts/`:
- `model.joblib` — trained RandomForest model
- `label_encoder.joblib` — encoder when labels are strings
- `metrics.json` — accuracy, per-split sizes, best params
- `confusion_matrix.png` — confusion matrix on test set
- `feature_importances.png` — RF feature importances

4. **Predict on a CSV**
Prepare a CSV **without the `label` column** (or with label if you just want to compare later). Example reusing the test split saved by `train.py`:
```bash
python src/predict.py --model artifacts/model.joblib --csv artifacts/test_X.csv --out preds.csv
```

5. **Notes**
- By default, `train.py` standardizes features using `StandardScaler` (in a Pipeline).
- It optionally runs a lightweight `GridSearchCV` to tune `max_depth` & `max_features`. Disable with `--no-tune`.
- You can control split sizes and random seeds with CLI flags.

## CLI Usage

### Train
```
python src/train.py --csv <path/to/train.csv> --out <artifacts_dir> [options]

Options:
  --test-size FLOAT         Test split size (default 0.2)
  --val-size FLOAT          Validation split size (default 0.1)
  --random-state INT        Random seed (default 42)
  --n-estimators INT        Number of trees (default 200)
  --max-depth INT           Max depth (default None)
  --max-features {sqrt,log2,auto} or INT — optional
  --no-tune                 Disable GridSearchCV
  --plot-importances        Save feature_importances.png
```

### Predict
```
python src/predict.py --model <artifacts/model.joblib> --csv <unlabeled.csv> --out <preds.csv>
```

## How to use your own images
1. Convert your images to a CSV of flattened pixels (e.g., 28×28 → 784 columns) plus a `label` column.
2. Make sure pixel columns are numeric. Labels can be strings; we will encode them.
3. Run `train.py` as shown above.

---

Made for MyCaptain-style ML project tasks. Good luck & have fun!
