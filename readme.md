# Sanctions Name-Screening & Threshold Tuning Engine

An end-to-end FinCrime compliance pipeline and **interactive threshold simulator** that ingests live **OFAC SDN & Alias (ALT)** watchlists into SQLite, benchmarks **Jaro-Winkler** vs. **Levenshtein Token Sort Ratio** against 5,000 synthetic customers, and models the operational trade-off between **False Positive alert volume** and **False Negative regulatory risk**.

> **Live Interactive Simulator:** [Launch Streamlit App](<https://sanctions-screening-engine.streamlit.app/>) *(adjust matching thresholds, test asymmetric hybrid rules, and model L1 pod capacity in real time)*

---

## Business Problem
Sanctions screening engines face a constant operational tension:
- **Thresholds set too low** flood L1/L2 compliance pods with false positives, driving up operational costs, SLA pressure, and analyst fatigue.
- **Thresholds set too high** miss obfuscated sanctioned entities (typos, transliterations, missing middle names, or reordered tokens), creating severe regulatory exposure.

This project quantifies that trade-off using live OFAC data and translates technical match scores directly into **estimated L1 analyst review hours and pod workload**.

---

## Architecture & Pipeline
1. **`src/01_ingest_ofac.py`** — Cleans raw headerless OFAC `SDN.CSV` and `ALT.CSV` files (handling `-0-` nulls, Latin-1 encoding, Unicode NFKD diacritic stripping, and corporate suffix removal) and loads **19,635 entities / 39,221 searchable names** into a normalized SQLite database.
2. **`src/02_generate_customers.py`** — Generates a reproducible (`seed=42`) labeled test set of **5,000 customers**: 4,850 clean international customers (80% individuals, 20% corporates) + 150 obfuscated OFAC true matches evenly split across 5 real-world failure modes (`typo_swap`, `typo_drop`, `transliteration`, `token_reorder`, `token_drop`).
3. **`src/03_run_screening.py`** — Executes ~196M pairwise comparisons in 4.5 seconds using multi-threaded `rapidfuzz.process.cdist`, persisting all candidate alerts (`>= 70%`) deduplicated to the strongest hit per `(customer_id, ent_num)`.
4. **`src/04_tune_thresholds.py`** — Evaluates thresholds from 75% to 98% across Jaro-Winkler, Token Sort Ratio, and Hybrid (OR), exporting summary metrics and static analysis charts to `outputs/`.
5. **`src/05_export_app_data.py`** — Exports `customers` and `screening_alerts` into compressed Parquet files (`data/app_data/`) for instant in-memory loading.
6. **`app.py`** — Interactive **Streamlit + Plotly** simulator for live threshold tuning, asymmetric hybrid rule testing (`TSR >= X` OR `JW >= Y`), pod capacity modeling, and exact False Negative entity drilldowns.

---

## Key Findings

| Strategy | Threshold | True Positives (of 150) | False Negatives | Recall (%) | False Positive Alerts | Est. Analyst Hours (3 min/alert) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Jaro-Winkler** | 80% | 129 | 21 | 86.00% | 18,085 | 910.7 hrs |
| **Jaro-Winkler** | 88% | 118 | 32 | 78.67% | 1,844 | 98.1 hrs |
| **Token Sort Ratio** | **80%** | **144** | **6** | **96.00%** | **448** | **29.6 hrs** |
| **Token Sort Ratio** | **84%** | **138** | **12** | **92.00%** | **142** | **14.0 hrs** |
| **Token Sort Ratio** | 88% | 133 | 17 | 88.67% | 47 | 9.0 hrs |
| **Hybrid (OR)** | 86% | 150 | 0 | 100.00% | 3,578 | 186.4 hrs |
| **Hybrid (OR)** | 90% | 145 | 5 | 96.67% | 911 | 52.8 hrs |

### Threshold Trade-off Curve
![Threshold Trade-off Curve](outputs/threshold_tradeoff_curve.png)

### False Negative Breakdown by Obfuscation Type (88% Threshold)
![Failure Mode Breakdown](outputs/failure_mode_breakdown.png)

---

## Compliance Recommendation
- **Primary Operating Point (`Token Sort Ratio >= 80%`):** Delivers **96.0% recall** with only **448 false positives (29.6 analyst hours)**—cutting false-positive volume by **97.5%** compared to Jaro-Winkler at the same threshold while catching 15 more sanctioned entities.
- **High-Efficiency Operating Point (`Token Sort Ratio >= 84%`):** Cuts analyst workload in half (**14.0 hours / 142 FP alerts**) while maintaining **92.0% recall**.
- **Asymmetric Hybrid Rule (`TSR >= 84%` OR `JW >= 95%`):** A symmetric `OR` rule achieves 100% recall at 86% but inherits Jaro-Winkler's precision collapse (3,578 FP alerts). An asymmetric hybrid rule (testable live in `app.py`) captures high-confidence prefix matches without inflating L1 queues.

---