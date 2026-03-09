# Vendor Sales ML

Production-style ML project with two workflows:

1. **Freight Cost Regression** (`script/`)
2. **Invoice Risk Flagging Classification + FastAPI Serving** (`invoice_flagging/` + `app/`)

This repository demonstrates SQL feature engineering, model training/evaluation, model serialization, and API deployment.

## Quick Links

- Project summary (job-ready): [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md)
- API details: [`API_README.md`](API_README.md)

## Business Objective

- Predict freight-related outcomes from purchase/invoice data.
- Flag risky invoices for review using a supervised classification model.
- Serve predictions through a REST API for integration with dashboards or applications.

## What This Project Covers

- Data extraction from SQLite (`data/inventory.db`)
- Feature engineering from joined purchase/invoice tables
- Model training with scikit-learn
- Hyperparameter tuning with `GridSearchCV`
- Model evaluation with classification/regression metrics
- Model packaging (`joblib`)
- FastAPI deployment for live inference

## Repository Structure

```text
app/                        # FastAPI app (professional API structure)
  api/
    routes.py
    schemas.py
  core/
    config.py
  services/
    predictor.py
  main.py

invoice_flagging/           # Classification training pipeline
  data_preprocessing.py
  model_evaluate.py
  train.py

script/                     # Existing regression pipeline
  data_preprocessing.py
  model_evaluate.py
  train.py

models/                     # Saved models
  predict_freight_model.pkl
  invoice_flag_rf_model.pkl

data/
  inventory.db

notebook/
  invoice_flagging.ipynb
  predicting_Freignt_Cost.ipynb
```

## Invoice Risk Flagging Pipeline

### Label Logic

`flag_invoice = 1` when either condition is true:

- `abs(invoice_dollar - total_item_dollars) > 5`
- `avg_receiving_delay > 10`

Otherwise `flag_invoice = 0`.

### Training Flow

1. Query and engineer invoice features from DB.
2. Build target label (`flag_invoice`).
3. Train/test split with stratification.
4. Scale features (`StandardScaler`).
5. Tune `RandomForestClassifier` via `GridSearchCV` (F1 score).
6. Evaluate with accuracy, classification report, confusion matrix.
7. Save model bundle:
   - trained model
   - scaler
   - feature list

### Run Training

```bash
python invoice_flagging/train.py
```

Saved artifact:

- `models/invoice_flag_rf_model.pkl`

## Freight Regression Pipeline

The regression pipeline remains in `script/` and trains:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

It selects the best model by lowest MAE and saves:

- `models/predict_freight_model.pkl`

Run:

```bash
python script/train.py
```

## API Deployment (Invoice Flagging)

### Install

```bash
python -m pip install -r requirements_api.txt
```

### Run

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

PowerShell shortcut:

```powershell
.\start_api.ps1
```

### Endpoints

- `GET /`
- `GET /health`
- `POST /predict`
- `POST /predict/batch`

Swagger docs:

- `http://127.0.0.1:8000/docs`

## Example API Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"invoice_quantity\":6,\"invoice_dollar\":214.26,\"Freight\":3.47,\"days_po_to_invoice\":14,\"days_to_pay\":43,\"total_brands\":1,\"total_item_quantity\":6,\"total_item_dollars\":214.26,\"avg_receiving_delay\":12}"
```

## Tech Stack

- Python 3.12
- pandas, scikit-learn, joblib
- SQLite
- FastAPI + Uvicorn

## Notes for Reviewers / Hiring Teams

This project is structured to show:

- End-to-end ML engineering from raw data to deployment
- Clean API separation (`app/api`, `app/services`, `app/core`)
- Practical model packaging for reproducible inference
- Realistic project organization suitable for team environments
