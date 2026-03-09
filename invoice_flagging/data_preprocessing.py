import sqlite3

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_invoice_features(db_path: str) -> pd.DataFrame:
    query = """
    WITH purchase_agg AS (
        SELECT
            p.PONumber,
            COUNT(DISTINCT p.Brand) AS total_brands,
            SUM(p.Quantity) AS total_item_quantity,
            SUM(p.Dollars) AS total_item_dollars,
            AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
        FROM Purchases p
        GROUP BY p.PONumber
    )
    SELECT
        vi.Quantity AS invoice_quantity,
        vi.Dollars AS invoice_dollar,
        vi.Freight,
        julianday(vi.InvoiceDate) - julianday(vi.PODate) AS days_po_to_invoice,
        julianday(vi.PayDate) - julianday(vi.InvoiceDate) AS days_to_pay,
        pa.total_brands,
        pa.total_item_quantity,
        pa.total_item_dollars,
        pa.avg_receiving_delay
    FROM vendor_invoice vi
    LEFT JOIN purchase_agg pa
        ON vi.PONumber = pa.PONumber
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def create_invoice_risk_label(row: pd.Series) -> int:
    if abs(row["invoice_dollar"] - row["total_item_dollars"]) > 5:
        return 1
    if row["avg_receiving_delay"] > 10:
        return 1
    return 0


def features(df: pd.DataFrame):
    data = df.copy()
    data["flag_invoice"] = data.apply(create_invoice_risk_label, axis=1)
    x = data.drop(columns=["flag_invoice"])
    y = data["flag_invoice"].astype(int)
    return x, y


def split_data(x, y, test_size=0.2, random_state=45):
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def scale_feature(x_train, x_test):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, scaler
