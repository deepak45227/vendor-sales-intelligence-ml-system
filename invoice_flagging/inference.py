import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_preprocessing import load_invoice_features


def load_input_data(db_path: str, csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        return pd.read_csv(csv_path)
    return load_invoice_features(db_path)


def run_inference(model_path: str, db_path: str, csv_path: str | None, output_path: str):
    bundle = joblib.load(model_path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]

    data = load_input_data(db_path=db_path, csv_path=csv_path)
    missing_features = [col for col in feature_names if col not in data.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    x = data[feature_names].copy()
    x_scaled = scaler.transform(x)

    pred = model.predict(x_scaled)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(x_scaled)[:, 1]
    else:
        prob = [None] * len(pred)

    result = data.copy()
    result["predicted_flag_invoice"] = pred
    result["risk_probability"] = prob
    result.to_csv(output_path, index=False)

    print(f"Inference completed. Output saved to: {output_path}")
    print(result[["predicted_flag_invoice", "risk_probability"]].head())


def parse_args():
    parser = argparse.ArgumentParser(description="Run invoice flagging model inference")
    parser.add_argument(
        "--model-path",
        default="models/invoice_flag_rf_model.pkl",
        help="Path to saved model bundle",
    )
    parser.add_argument(
        "--db-path",
        default="data/inventory.db",
        help="SQLite DB path used when --csv-path is not provided",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Optional input CSV path. If provided, DB is ignored.",
    )
    parser.add_argument(
        "--output-path",
        default="invoice_flagging/prediction_output.csv",
        help="Path to save inference output CSV",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    run_inference(
        model_path=args.model_path,
        db_path=args.db_path,
        csv_path=args.csv_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
