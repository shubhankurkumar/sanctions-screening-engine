"""
05_export_app_data.py
Exports customers and screening_alerts from screening.db to compressed Parquet files
for fast loading in the Streamlit web app and lightweight GitHub deployment.
"""

import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "screening.db"
APP_DATA_DIR = BASE_DIR / "data" / "app_data"


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run scripts 01-03 first.")

    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        customers_df = pd.read_sql_query("SELECT * FROM customers;", conn)
        alerts_df = pd.read_sql_query(
            """
            SELECT customer_id, matched_ent_num, matched_name, jw_score, tsr_score
            FROM screening_alerts;
            """,
            conn,
        )

    # Downcast float64 -> float32 to keep file size tiny for GitHub
    alerts_df["jw_score"] = alerts_df["jw_score"].astype("float32")
    alerts_df["tsr_score"] = alerts_df["tsr_score"].astype("float32")

    cust_path = APP_DATA_DIR / "customers.parquet"
    alerts_path = APP_DATA_DIR / "alerts.parquet"

    customers_df.to_parquet(cust_path, index=False)
    alerts_df.to_parquet(alerts_path, index=False)

    print("App data exported successfully:")
    print(f"  {cust_path} ({cust_path.stat().st_size / 1024:.1f} KB)")
    print(f"  {alerts_path} ({alerts_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()