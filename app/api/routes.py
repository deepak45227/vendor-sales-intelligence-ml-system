from typing import List

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from app.api.schemas import InvoiceFeatures, PredictionResponse


router = APIRouter()


@router.get("/")
def root():
    return {"service": "invoice-flagging", "status": "running"}


@router.get("/health")
def health(request: Request):
    return {"status": "ok", "model_path": request.app.state.model_path}


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: InvoiceFeatures, request: Request):
    try:
        input_df = pd.DataFrame([payload.model_dump()])
        output = request.app.state.predictor.predict(input_df)
        return PredictionResponse(
            predicted_flag_invoice=int(output.loc[0, "predicted_flag_invoice"]),
            risk_probability=float(output.loc[0, "risk_probability"]),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict/batch")
def predict_batch(payload: List[InvoiceFeatures], request: Request):
    if not payload:
        raise HTTPException(status_code=400, detail="Payload cannot be empty")

    try:
        input_df = pd.DataFrame([item.model_dump() for item in payload])
        output = request.app.state.predictor.predict(input_df)
        records = output[["predicted_flag_invoice", "risk_probability"]].to_dict(orient="records")
        for row in records:
            row["predicted_flag_invoice"] = int(row["predicted_flag_invoice"])
            row["risk_probability"] = float(row["risk_probability"])
        return {"count": len(records), "predictions": records}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

