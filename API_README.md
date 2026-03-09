# Invoice Flagging API

FastAPI service that loads the trained invoice-flagging model bundle and serves real-time predictions.
This API is a sub-module of the **Vendor Sales ML** project.

Related docs:
- Project overview: [`README.md`](README.md)
- Job-ready summary: [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md)

## API Architecture

```text
app/
  api/
    routes.py      # HTTP endpoints
    schemas.py     # request/response models
  core/
    config.py      # environment configuration
  services/
    predictor.py   # model loading + inference logic
  main.py          # FastAPI app entrypoint
```

## Prerequisites

- Trained model bundle exists at:
  - `models/invoice_flag_rf_model.pkl`
- Python dependencies installed:

```bash
python -m pip install -r requirements_api.txt
```

## Run API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

PowerShell shortcut:

```powershell
.\start_api.ps1
```

## Endpoints

### `GET /`
Service metadata/status.

### `GET /health`
Health check with active model path.

### `POST /predict`
Single-record prediction.

Request body:

```json
{
  "invoice_quantity": 6,
  "invoice_dollar": 214.26,
  "Freight": 3.47,
  "days_po_to_invoice": 14,
  "days_to_pay": 43,
  "total_brands": 1,
  "total_item_quantity": 6,
  "total_item_dollars": 214.26,
  "avg_receiving_delay": 12
}
```

Response body:

```json
{
  "predicted_flag_invoice": 1,
  "risk_probability": 0.975
}
```

### `POST /predict/batch`
Batch prediction with a list of records.

## Swagger

- `http://127.0.0.1:8000/docs`

## Environment Variables

- `MODEL_PATH` (default: `models/invoice_flag_rf_model.pkl`)
- `API_TITLE` (default: `Invoice Flagging API`)
- `API_DESCRIPTION` (default from config)
- `API_VERSION` (default: `1.0.0`)
