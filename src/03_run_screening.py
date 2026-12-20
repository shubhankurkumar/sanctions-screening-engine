"""
03_run_screening.py
Screens all 5,000 synthetic customers against all 39,221 normalized OFAC names
using two fuzzy-matching algorithms:
  1. Jaro-Winkler Similarity (scaled 0-100)
  2. Levenshtein Token Sort Ratio (0-100)

Stores all candidate alerts (where either score >= 70.0) in the
`screening_alerts` table in screening.db, deduplicated to the best match
per (customer_id, matched_ent_num).
"""

import sqlite3
import time
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "screening.db"

SCORE_FLOOR = 70.0   # Minimum score (on either algorithm) to log a candidate alert
BATCH_SIZE = 250     # Customers processed per batch (keeps RAM usage low)


# ---------------------------------------------------------------------------
# 2. Database Setup
# ---------------------------------------------------------------------------
def init_alerts_table(conn: sqlite3.Connection) -> None:
    """Creates the screening_alerts table, resetting it on each fresh run."""
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS screening_alerts;")
    cursor.execute("""
        CREATE TABLE screening_alerts (
            alert_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id     INTEGER NOT NULL,
            matched_ent_num INTEGER NOT NULL,
            matched_name    TEXT NOT NULL,
            jw_score        REAL NOT NULL,
            tsr_score       REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (matched_ent_num) REFERENCES watchlist_entities(ent_num)
        );
    """)
    cursor.execute("CREATE INDEX idx_alerts_customer ON screening_alerts(customer_id);")
    cursor.execute("CREATE INDEX idx_alerts_scores ON screening_alerts(jw_score, tsr_score);")
    conn.commit()


# ---------------------------------------------------------------------------
# 3. Batched Fuzzy Screening Engine
# ---------------------------------------------------------------------------
def run_screening(customers_df: pd.DataFrame, watchlist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes pairwise Jaro-Winkler and Token Sort Ratio scores in batches
    using RapidFuzz's multi-threaded C++ cdist implementation.
    """
    cust_ids = customers_df["customer_id"].to_numpy()
    cust_names = customers_df["normalized_name"].tolist()

    wl_ent_nums = watchlist_df["ent_num"].to_numpy()
    wl_names = watchlist_df["normalized_name"].tolist()

    alert_chunks = []
    total_customers = len(cust_names)

    for start in range(0, total_customers, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total_customers)
        batch_names = cust_names[start:end]
        batch_ids = cust_ids[start:end]

        # 1. Jaro-Winkler similarity (returns 0.0 - 1.0, scaled to 0 - 100)
        jw_matrix = process.cdist(
            batch_names,
            wl_names,
            scorer=JaroWinkler.normalized_similarity,
            dtype=np.float32,
            workers=-1,
        ) * 100.0

        # 2. Token Sort Ratio (returns 0 - 100)
        tsr_matrix = process.cdist(
            batch_names,
            wl_names,
            scorer=fuzz.token_sort_ratio,
            dtype=np.float32,
            workers=-1,
        )

        # Find all (customer_idx, watchlist_idx) pairs meeting the floor on either metric
        hit_mask = (jw_matrix >= SCORE_FLOOR) | (tsr_matrix >= SCORE_FLOOR)
        row_idxs, col_idxs = np.where(hit_mask)

        if len(row_idxs) > 0:
            chunk_df = pd.DataFrame({
                "customer_id": batch_ids[row_idxs],
                "matched_ent_num": wl_ent_nums[col_idxs],
                "matched_name": [wl_names[j] for j in col_idxs],
                "jw_score": np.round(jw_matrix[row_idxs, col_idxs], 2),
                "tsr_score": np.round(tsr_matrix[row_idxs, col_idxs], 2),
            })
            alert_chunks.append(chunk_df)

        print(f"  Screened {end:,} / {total_customers:,} customers...", end="\r")

    print()  # Newline after progress indicator

    if not alert_chunks:
        return pd.DataFrame(
            columns=["customer_id", "matched_ent_num", "matched_name", "jw_score", "tsr_score"]
        )

    all_alerts = pd.concat(alert_chunks, ignore_index=True)

    # Deduplicate: if a customer hits both a primary name and an alias of the same
    # entity (ent_num), keep the highest score per (customer_id, matched_ent_num).
    all_alerts["max_score"] = all_alerts[["jw_score", "tsr_score"]].max(axis=1)
    all_alerts = (
        all_alerts.sort_values("max_score", ascending=False)
        .drop_duplicates(subset=["customer_id", "matched_ent_num"], keep="first")
        .drop(columns=["max_score"])
        .reset_index(drop=True)
    )

    return all_alerts


# ---------------------------------------------------------------------------
# 4. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run scripts 01 and 02 first."
        )

    start_time = time.perf_counter()

    with sqlite3.connect(DB_PATH) as conn:
        customers_df = pd.read_sql_query(
            "SELECT customer_id, normalized_name FROM customers;", conn
        )
        watchlist_df = pd.read_sql_query(
            "SELECT ent_num, normalized_name FROM watchlist_names;", conn
        )

        print(
            f"Screening {len(customers_df):,} customers against "
            f"{len(watchlist_df):,} watchlist names (floor = {SCORE_FLOOR})..."
        )
        alerts_df = run_screening(customers_df, watchlist_df)

        init_alerts_table(conn)
        alerts_df.to_sql("screening_alerts", conn, if_exists="append", index=False)

    elapsed = time.perf_counter() - start_time
    print(f"\nScreening Complete in {elapsed:.1f} seconds:")
    print(f"  Total Candidate Alerts (>= {SCORE_FLOOR}) : {len(alerts_df):,}")
    print(f"  Unique Customers Flagged         : {alerts_df['customer_id'].nunique():,}")


if __name__ == "__main__":
    main()