"""
01_ingest_ofac.py
Ingests official OFAC SDN.CSV (primary entities) and ALT.CSV (aliases),
normalizes names for fuzzy screening, and loads them into a relational SQLite database.
"""

import re
import sqlite3
import unicodedata
from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Configuration & File Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "screening.db"

SDN_FILE = RAW_DATA_DIR / "SDN.CSV"
ALT_FILE = RAW_DATA_DIR / "ALT.CSV"

# Official OFAC CSV schemas (the raw files ship without header rows)
SDN_COLUMNS = [
    "ent_num", "sdn_name", "sdn_type", "program", "title", "call_sign",
    "vess_type", "tonnage", "grt", "vess_flag", "vess_owner", "remarks"
]

ALT_COLUMNS = [
    "ent_num", "alt_num", "alt_type", "alt_name", "alt_remarks"
]

# Common corporate suffixes to strip during name normalization
CORPORATE_SUFFIXES = {
    "LTD", "LIMITED", "LLC", "INC", "INCORPORATED", "CORP", "CORPORATION",
    "PLC", "CO", "COMPANY", "GMBH", "SA", "AG", "NV", "BV", "PVT", "LP", "LLP"
}


# ---------------------------------------------------------------------------
# 2. Name Normalization Helper
# ---------------------------------------------------------------------------
def normalize_name(name: str) -> str:
    """
    Standardizes entity and individual names for consistent fuzzy matching:
    1. Converts accented characters to ASCII equivalents (e.g., 'José' -> 'Jose').
    2. Uppercases all text.
    3. Replaces punctuation/hyphens with spaces.
    4. Removes common corporate legal suffixes.
    5. Collapses multiple spaces into a single space.
    """
    if not isinstance(name, str) or not name.strip():
        return ""

    # Decompose Unicode characters and drop diacritic marks
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))

    # Uppercase and replace non-alphanumeric characters with spaces
    text = text.upper()
    text = re.sub(r"[^A-Z0-9\s]", " ", text)

    # Tokenize and filter out standalone corporate suffixes
    tokens = [tok for tok in text.split() if tok not in CORPORATE_SUFFIXES]

    # Fallback: if stripping suffixes emptied the string, keep original tokens
    if not tokens:
        tokens = text.split()

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 3. Database Initialization
# ---------------------------------------------------------------------------
def init_database(conn: sqlite3.Connection) -> None:
    """Creates the normalized watchlist schema, resetting tables on each fresh run."""
    cursor = conn.cursor()

    # Enable foreign key enforcement in SQLite
    cursor.execute("PRAGMA foreign_keys = ON;")

    # Drop existing tables so re-running the script stays idempotent
    cursor.execute("DROP TABLE IF EXISTS watchlist_names;")
    cursor.execute("DROP TABLE IF EXISTS watchlist_entities;")

    # Primary entity metadata table
    cursor.execute("""
        CREATE TABLE watchlist_entities (
            ent_num   INTEGER PRIMARY KEY,
            sdn_name  TEXT NOT NULL,
            sdn_type  TEXT,
            program   TEXT
        );
    """)

    # Unified name lookup table (holds both primary names and aliases)
    cursor.execute("""
        CREATE TABLE watchlist_names (
            name_id         INTEGER PRIMARY KEY AUTOINCREMENT,
            ent_num         INTEGER NOT NULL,
            raw_name        TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            is_alias        INTEGER NOT NULL CHECK (is_alias IN (0, 1)),
            FOREIGN KEY (ent_num) REFERENCES watchlist_entities(ent_num)
        );
    """)

    # Indexes to speed up joins and downstream screening queries
    cursor.execute("CREATE INDEX idx_watchlist_ent_num ON watchlist_names(ent_num);")
    cursor.execute("CREATE INDEX idx_watchlist_norm_name ON watchlist_names(normalized_name);")

    conn.commit()


# ---------------------------------------------------------------------------
# 4. Data Loading & Cleaning
# ---------------------------------------------------------------------------
def load_ofac_csv(filepath: Path, columns: list[str]) -> pd.DataFrame:
    """
    Reads an OFAC CSV file, handles '-0-' null markers, strips whitespace,
    and drops trailing EOF/malformed rows.
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"Missing file: {filepath}. Download SDN.CSV and ALT.CSV into data/raw/."
        )

    df = pd.read_csv(
        filepath,
        header=None,
        names=columns,
        dtype=str,                 # Read everything as string first to avoid mixed-type errors
        na_values=["-0-", "-0- "], # OFAC's standard placeholder for NULL fields
        keep_default_na=True,
        encoding="latin-1"         # OFAC CSVs occasionally contain Latin-1 characters
    )

    # Strip leading/trailing whitespace from all string columns
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    # Convert ent_num to numeric; coerce drops trailing EOF markers (e.g., '\x1a')
    df["ent_num"] = pd.to_numeric(df["ent_num"], errors="coerce")
    df = df.dropna(subset=["ent_num"]).copy()
    df["ent_num"] = df["ent_num"].astype(int)

    return df


# ---------------------------------------------------------------------------
# 5. Main Ingestion Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading raw OFAC CSV files...")
    sdn_df = load_ofac_csv(SDN_FILE, SDN_COLUMNS)
    alt_df = load_ofac_csv(ALT_FILE, ALT_COLUMNS)

    # Clean sdn_type: OFAC leaves sdn_type blank/-0- for corporate entities
    sdn_df["sdn_type"] = sdn_df["sdn_type"].fillna("entity").str.lower()
    sdn_df["program"] = sdn_df["program"].fillna("UNKNOWN")

    # Drop any rows missing a primary name
    sdn_df = sdn_df.dropna(subset=["sdn_name"]).copy()

    # Prepare primary entities table
    entities_to_insert = sdn_df[["ent_num", "sdn_name", "sdn_type", "program"]].drop_duplicates(
        subset=["ent_num"]
    )

    # Build unified watchlist_names dataframe: Primary names (is_alias = 0)
    primary_names = pd.DataFrame({
        "ent_num": entities_to_insert["ent_num"],
        "raw_name": entities_to_insert["sdn_name"],
        "is_alias": 0
    })

    # Filter aliases to only those linked to a valid entity in SDN.CSV
    valid_ent_nums = set(entities_to_insert["ent_num"])
    alt_df = alt_df[
        alt_df["ent_num"].isin(valid_ent_nums) & alt_df["alt_name"].notna()
    ].copy()

    # Alias names (is_alias = 1)
    alias_names = pd.DataFrame({
        "ent_num": alt_df["ent_num"],
        "raw_name": alt_df["alt_name"],
        "is_alias": 1
    })

    # Combine primary names and aliases, then normalize
    all_names = pd.concat([primary_names, alias_names], ignore_index=True)
    all_names["normalized_name"] = all_names["raw_name"].apply(normalize_name)

    # Remove empty normalized names and exact duplicate (ent_num, normalized_name) pairs
    all_names = all_names[all_names["normalized_name"] != ""]
    all_names = all_names.drop_duplicates(subset=["ent_num", "normalized_name"])

    # Ensure data directory exists and write to SQLite
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        init_database(conn)

        entities_to_insert.to_sql(
            "watchlist_entities", conn, if_exists="append", index=False
        )
        all_names[["ent_num", "raw_name", "normalized_name", "is_alias"]].to_sql(
            "watchlist_names", conn, if_exists="append", index=False
        )

    # Print ingestion summary
    print("\nOFAC Ingestion Complete:")
    print(f"  Database saved to : {DB_PATH}")
    print(f"  Total Entities    : {len(entities_to_insert):,}")
    print(f"  Primary Names     : {(all_names['is_alias'] == 0).sum():,}")
    print(f"  Alias Names (AKA) : {(all_names['is_alias'] == 1).sum():,}")
    print(f"  Total Searchable  : {len(all_names):,}")


if __name__ == "__main__":
    main()