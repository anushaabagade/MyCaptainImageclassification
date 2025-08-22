\
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump

from utils import plot_confusion_matrix

def main():
    parser = argparse.ArgumentParser(description="Train RandomForest on CSV image data")
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV with label + pixel columns")
    parser.add_argument("--out", type=str, default="artifacts", help="Output directory for artifacts")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size")
    parser.add_argument("--val-size", type=float, default=0.1, help="Validation split size (taken from train)")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--max-features", type=str, default=None, help="sqrt, log2, auto, or int")
    parser.add_argument("--no-tune", action="store_true", help="Disable GridSearchCV hyperparameter tuning")
    parser.add_argument("--plot-importances", action="store_true", help="Plot feature importances")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column.")

    y = df["label"].copy()
    X = df.drop(columns=["label"]).copy()

    # Label-encode if labels are strings
    le = None
    if y.dtype == "object":
        le = LabelEncoder()
        y = le.fit_transform(y)
        dump(le, out_dir / "label_encoder.joblib")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # Further split train into train/val
    val_size = args.val_size
    if val_size > 0:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=args.random_state, stratify=y_train
        )
        # Save val/test for later optional analysis/prediction
        pd.DataFrame(X_val).to_csv(out_dir / "val_X.csv", index=False)
        pd.Series(y_val).to_csv(out_dir / "val_y.csv", index=False)
    else:
        X_val = y_val = None

    pd.DataFrame(X_test).to_csv(out_dir / "test_X.csv", index=False)
    pd.Series(y_test).to_csv(out_dir / "test_y.csv", index=False)

    # Build pipeline: Standardize features -> RandomForest
    rf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        max_features=None if args.max_features in (None, "None", "") else args.max_features,
        random_state=args.random_state,
        n_jobs=-1,
    )
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("rf", rf),
    ])

    best_params = None
    if args.no_tune:
        pipe.fit(X_train, y_train)
    else:
        # Lightweight hyperparameter search
        param_grid = {
            "rf__n_estimators": [args.n_estimators, max(100, args.n_estimators//2), args.n_estimators*2],
            "rf__max_depth": [args.max_depth, None, 10, 20],
            "rf__max_features": [args.max_features if args.max_features not in (None, "None", "") else "sqrt", "log2", None],
        }
        gs = GridSearchCV(pipe, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1, scoring="accuracy")
        gs.fit(X_train, y_train)
        pipe = gs.best_estimator_
        best_params = gs.best_params_

    # Evaluate
    y_pred = pipe.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Save confusion matrix
    labels = np.unique(y_test)
    plot_confusion_matrix(y_test, y_pred, labels=labels, out_path=out_dir / "confusion_matrix.png")

    # Optional: feature importances
    if args.plot_importances:
        import matplotlib.pyplot as plt
        importances = pipe.named_steps["rf"].feature_importances_
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(importances)
        ax.set_title("RandomForest Feature Importances")
        ax.set_xlabel("Feature index")
        ax.set_ylabel("Importance")
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importances.png", dpi=150)
        plt.close(fig)

    # Save model
    dump(pipe, out_dir / "model.joblib")

    # Save metrics
    metrics = {
        "test_accuracy": float(test_acc),
        "best_params": best_params,
        "splits": {
            "train": int(len(X_train)),
            "val": int(len(X_val)) if X_val is not None else 0,
            "test": int(len(X_test)),
        },
        "report": report,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Saved artifacts to: {out_dir.resolve()}")
    print(f"Test Accuracy: {test_acc:.4f}")
    if best_params:
        print(f"Best Params: {best_params}")

if __name__ == "__main__":
    main()
