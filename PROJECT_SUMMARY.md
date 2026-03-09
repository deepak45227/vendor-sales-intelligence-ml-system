# Project Summary - Vendor Sales ML

## Project Name
**Vendor Sales ML: Freight Prediction + Invoice Risk Flagging**

## Context
This project is part of the broader **Vendor Sales** analytics work.  
It combines two machine learning solutions on vendor purchase/invoice data:

1. **Freight Cost Regression** for freight value estimation.
2. **Invoice Risk Flagging Classification** to identify potentially risky invoices.

## Business Problem
- Freight cost and invoice quality directly affect profitability and operational control.
- Manual invoice review does not scale.
- Teams need fast, consistent, explainable risk screening.

## Solution Delivered
- Built a data pipeline from SQLite (`data/inventory.db`) with SQL feature engineering.
- Created a binary risk label (`flag_invoice`) from business rules.
- Trained and tuned a `RandomForestClassifier` with `GridSearchCV` (F1-optimized).
- Packaged model + scaler + feature schema using `joblib`.
- Exposed predictions through a production-style **FastAPI** service.

## Core Features Used
- `invoice_quantity`
- `invoice_dollar`
- `Freight`
- `days_po_to_invoice`
- `days_to_pay`
- `total_brands`
- `total_item_quantity`
- `total_item_dollars`
- `avg_receiving_delay`

## Label Definition
`flag_invoice = 1` when:
- `abs(invoice_dollar - total_item_dollars) > 5`, or
- `avg_receiving_delay > 10`

Else `flag_invoice = 0`.

## Architecture (Professional Structure)
```text
app/
  api/        # HTTP routes and schemas
  core/       # configuration
  services/   # model loading and inference
invoice_flagging/  # model training pipeline
script/           # legacy freight regression pipeline
models/           # saved artifacts
```

## Deployment
- Framework: **FastAPI**
- Server: **Uvicorn**
- Endpoints:
  - `GET /health`
  - `POST /predict`
  - `POST /predict/batch`

## Business Value
- Faster review of incoming invoices.
- Early risk detection for finance/ops workflows.
- Reusable API for dashboards and downstream systems.
- Strong foundation for future MLOps expansion (monitoring, retraining, CI/CD).

## My Role / Contributions
- Data querying and feature engineering
- Label design and preprocessing
- Model training/tuning/evaluation
- Inference packaging and API service design
- Project refactor to production-style folder architecture

## Quick Links
- Full project docs: [`README.md`](README.md)
- API docs: [`API_README.md`](API_README.md)

