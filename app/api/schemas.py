from pydantic import BaseModel


class InvoiceFeatures(BaseModel):
    invoice_quantity: float
    invoice_dollar: float
    Freight: float
    days_po_to_invoice: float
    days_to_pay: float
    total_brands: float
    total_item_quantity: float
    total_item_dollars: float
    avg_receiving_delay: float


class PredictionResponse(BaseModel):
    predicted_flag_invoice: int
    risk_probability: float | None

