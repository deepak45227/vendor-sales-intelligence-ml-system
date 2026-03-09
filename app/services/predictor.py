import joblib
import pandas as pd


class InvoiceFlagPredictor:
    def __init__(self, model_path: str):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        # Force single process prediction for restricted Windows environments.
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        self.scaler = bundle["scaler"]
        self.feature_names = bundle["feature_names"]

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        missing_features = [col for col in self.feature_names if col not in data.columns]
        if missing_features:
            raise ValueError(f"Missing feature columns: {missing_features}")

        x = data[self.feature_names].copy()
        x_scaled = self.scaler.transform(x)

        pred = self.model.predict(x_scaled)
        if hasattr(self.model, "predict_proba"):
            prob = self.model.predict_proba(x_scaled)[:, 1]
        else:
            prob = [None] * len(pred)

        result = data.copy()
        result["predicted_flag_invoice"] = pred
        result["risk_probability"] = prob
        return result

