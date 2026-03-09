import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_path: str = os.getenv("MODEL_PATH", "models/invoice_flag_rf_model.pkl")
    api_title: str = os.getenv("API_TITLE", "Invoice Flagging API")
    api_description: str = os.getenv(
        "API_DESCRIPTION",
        "Predict invoice risk flag using trained RandomForest model.",
    )
    api_version: str = os.getenv("API_VERSION", "1.0.0")


settings = Settings()

