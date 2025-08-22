\
import argparse
import pandas as pd
from pathlib import Path
from joblib import load

def main():
    parser = argparse.ArgumentParser(description="Predict with a trained RandomForest model on CSV data (without label column).")
    parser.add_argument("--model", type=str, required=True, help="Path to model.joblib")
    parser.add_argument("--csv", type=str, required=True, help="CSV to predict on (no 'label' column required)")
    parser.add_argument("--out", type=str, default="preds.csv", help="Output CSV to save predictions")
    args = parser.parse_args()

    pipe = load(args.model)
    X = pd.read_csv(args.csv)

    # If 'label' exists, drop it for prediction but keep it to merge later
    y_true = None
    if "label" in X.columns:
        y_true = X["label"].copy()
        X = X.drop(columns=["label"])

    y_pred = pipe.predict(X)

    out_path = Path(args.out)
    df_out = pd.DataFrame({"pred": y_pred})
    if y_true is not None:
        df_out["true"] = y_true.values

    df_out.to_csv(out_path, index=False)
    print(f"Saved predictions to: {out_path.resolve()}")
    if y_true is not None:
        acc = (df_out["pred"] == df_out["true"]).mean()
        print(f"Accuracy on provided labels: {acc:.4f}")

if __name__ == "__main__":
    main()
