"""
02_generate_customers.py
Generates a labeled synthetic customer dataset (5,000 records) in screening.db:
  - 4,850 Clean Customers (is_true_match = 0) across international locales
  - 150 Obfuscated True Matches (is_true_match = 1) sampled from OFAC watchlist_names
    and mutated to simulate real-world sanctions screening edge cases.
"""

import random
import re
import sqlite3
import unicodedata
from pathlib import Path
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------------------
# 1. Configuration & Reproducibility
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "screening.db"

RANDOM_SEED = 42
NUM_CLEAN_CUSTOMERS = 4850
NUM_TRUE_MATCHES = 150

# Latin-script international locales so names normalize cleanly to ASCII
FAKER_LOCALES = ["en_US", "en_GB", "en_IN", "es_ES", "de_DE", "fr_FR", "tr_TR"]

CORPORATE_SUFFIXES = {
    "LTD", "LIMITED", "LLC", "INC", "INCORPORATED", "CORP", "CORPORATION",
    "PLC", "CO", "COMPANY", "GMBH", "SA", "AG", "NV", "BV", "PVT", "LP", "LLP"
}

# Common phonetic / transliteration drift pairs seen in sanctions screening
TRANSLITERATION_RULES = [
    ("MUHAMMAD", "MOHAMMED"), ("MOHAMMED", "MUHAMMAD"),
    ("MOHAMMAD", "MUHAMMED"), ("YUSUF", "YOUSEF"),
    ("YOUSEF", "YUSUF"), ("HUSSEIN", "HUSSAIN"),
    ("HUSSAIN", "HUSSEIN"), ("ABDUL", "ABDEL"),
    ("ABDEL", "ABDUL"), ("ALEXANDER", "ALEKSANDR"),
    ("ALEKSANDR", "ALEXANDER"), ("SERGEY", "SERGEI"),
    ("SERGEI", "SERGEY"), ("PH", "F"), ("CK", "K"),
    ("KH", "K"), ("SH", "CH"), ("OU", "U"), ("EE", "I"),
    ("Q", "K"), ("K", "Q"), ("Z", "S"), ("V", "W"), ("W", "V")
]


# ---------------------------------------------------------------------------
# 2. Name Normalization Helper (Identical to 01_ingest_ofac.py)
# ---------------------------------------------------------------------------
def normalize_name(name: str) -> str:
    """Standardizes names using the exact same pipeline as watchlist ingestion."""
    if not isinstance(name, str) or not name.strip():
        return ""

    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.upper()
    text = re.sub(r"[^A-Z0-9\s]", " ", text)

    tokens = [tok for tok in text.split() if tok not in CORPORATE_SUFFIXES]
    if not tokens:
        tokens = text.split()

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 3. Obfuscation / Mutation Functions
# ---------------------------------------------------------------------------
def mutate_typo_swap(name: str, rng: random.Random) -> str:
    """Swaps two adjacent letters in a randomly chosen word (e.g., VLADIMIR -> VALDIMIR)."""
    words = name.split()
    eligible = [i for i, w in enumerate(words) if len(w) >= 4]
    if not eligible:
        return name

    idx = rng.choice(eligible)
    word = list(words[idx])
    pos = rng.randint(1, len(word) - 2)  # Avoid swapping index 0 too often
    word[pos], word[pos + 1] = word[pos + 1], word[pos]
    words[idx] = "".join(word)
    return " ".join(words)


def mutate_typo_drop(name: str, rng: random.Random) -> str:
    """Deletes a single character from a word (simulates data-entry omission)."""
    words = name.split()
    eligible = [i for i, w in enumerate(words) if len(w) >= 5]
    if not eligible:
        return name

    idx = rng.choice(eligible)
    word = words[idx]
    pos = rng.randint(1, len(word) - 2)
    words[idx] = word[:pos] + word[pos + 1:]
    return " ".join(words)


def mutate_transliteration(name: str, rng: random.Random) -> str:
    """Applies a phonetic/transliteration substitution; falls back to typo_drop if none match."""
    rules = TRANSLITERATION_RULES.copy()
    rng.shuffle(rules)

    for src, dst in rules:
        if src in name:
            return name.replace(src, dst, 1)

    # Fallback if no rule matches the sampled name
    return mutate_typo_drop(name, rng)


def mutate_token_reorder(name: str, rng: random.Random) -> str:
    """Reorders name tokens (e.g., 'SMITH JOHN' -> 'JOHN SMITH')."""
    words = name.split()
    if len(words) < 2:
        return name

    if len(words) == 2:
        return f"{words[1]} {words[0]}"

    # Move the first token (often surname in OFAC) to the end
    return " ".join(words[1:] + [words[0]])


def mutate_token_drop(name: str, rng: random.Random) -> str:
    """Drops a middle token from a 3+ word name (e.g., missing middle name)."""
    words = name.split()
    if len(words) >= 3:
        drop_idx = rng.randint(1, len(words) - 2)
        return " ".join(words[:drop_idx] + words[drop_idx + 1:])

    # Fallback for 2-word names: apply a typo swap instead
    return mutate_typo_swap(name, rng)


MUTATION_FUNCS = {
    "typo_swap": mutate_typo_swap,
    "typo_drop": mutate_typo_drop,
    "transliteration": mutate_transliteration,
    "token_reorder": mutate_token_reorder,
    "token_drop": mutate_token_drop,
}


# ---------------------------------------------------------------------------
# 4. Database Setup & Dataset Generation
# ---------------------------------------------------------------------------
def init_customers_table(conn: sqlite3.Connection) -> None:
    """Creates the customers table in screening.db, resetting it on each run."""
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS customers;")
    cursor.execute("""
        CREATE TABLE customers (
            customer_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name       TEXT NOT NULL,
            normalized_name TEXT NOT NULL,
            is_true_match   INTEGER NOT NULL CHECK (is_true_match IN (0, 1)),
            source_ent_num  INTEGER,
            mutation_type   TEXT NOT NULL
        );
    """)
    cursor.execute("CREATE INDEX idx_customers_true_match ON customers(is_true_match);")
    conn.commit()


def generate_clean_customers(count: int, rng: random.Random) -> list[dict]:
    """Generates clean background customers (80% individuals, 20% companies)."""
    fakers = [Faker(loc) for loc in FAKER_LOCALES]
    for i, f in enumerate(fakers):
        f.seed_instance(RANDOM_SEED + i)

    clean_records = []
    while len(clean_records) < count:
        fake = rng.choice(fakers)
        # 80% individuals, 20% corporate entities to mirror a realistic bank book
        raw_name = fake.name() if rng.random() < 0.80 else fake.company()
        norm_name = normalize_name(raw_name)

        if norm_name:
            clean_records.append({
                "full_name": raw_name,
                "normalized_name": norm_name,
                "is_true_match": 0,
                "source_ent_num": None,
                "mutation_type": "clean",
            })

    return clean_records


def generate_true_matches(conn: sqlite3.Connection, count: int, rng: random.Random) -> list[dict]:
    """
    Samples real OFAC watchlist names and applies controlled obfuscations
    (30 records per mutation type across 5 mutation categories).
    """
    # Pull multi-word names of reasonable length so mutations are realistic
    query = """
        SELECT ent_num, normalized_name
        FROM watchlist_names
        WHERE LENGTH(normalized_name) >= 8
          AND normalized_name LIKE '% %'
    """
    watchlist_df = pd.read_sql_query(query, conn)

    # Sample unique entities so we don't duplicate the same sanctioned person
    sampled = watchlist_df.drop_duplicates(subset=["ent_num"]).sample(
        n=count, random_state=RANDOM_SEED
    )

    mutation_names = list(MUTATION_FUNCS.keys())
    true_match_records = []

    for idx, row in enumerate(sampled.itertuples(index=False)):
        # Distribute evenly across the 5 mutation types (30 each)
        m_type = mutation_names[idx % len(mutation_names)]
        mutated_name = MUTATION_FUNCS[m_type](row.normalized_name, rng)

        true_match_records.append({
            "full_name": mutated_name,
            "normalized_name": normalize_name(mutated_name),
            "is_true_match": 1,
            "source_ent_num": int(row.ent_num),
            "mutation_type": m_type,
        })

    return true_match_records


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run 01_ingest_ofac.py first."
        )

    rng = random.Random(RANDOM_SEED)

    with sqlite3.connect(DB_PATH) as conn:
        init_customers_table(conn)

        print(f"Generating {NUM_CLEAN_CUSTOMERS:,} clean synthetic customers...")
        clean_rows = generate_clean_customers(NUM_CLEAN_CUSTOMERS, rng)

        print(f"Generating {NUM_TRUE_MATCHES:,} obfuscated OFAC true matches...")
        match_rows = generate_true_matches(conn, NUM_TRUE_MATCHES, rng)

        # Combine and shuffle so true matches are distributed randomly
        all_customers = clean_rows + match_rows
        rng.shuffle(all_customers)

        customers_df = pd.DataFrame(all_customers)
        customers_df.to_sql("customers", conn, if_exists="append", index=False)

    # Print summary and sample mutations
    print("\nSynthetic Customer Generation Complete:")
    print(f"  Total Customers : {len(customers_df):,}")
    print("\nBreakdown by Mutation Type:")
    print(customers_df["mutation_type"].value_counts().to_string())

    print("\nSample Obfuscated True Matches:")
    sample_matches = customers_df[customers_df["is_true_match"] == 1].head(5)
    for row in sample_matches.itertuples(index=False):
        print(f"  [{row.mutation_type:<15}] ent_num={row.source_ent_num} -> {row.full_name}")


if __name__ == "__main__":
    main()