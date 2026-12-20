"""
04_tune_thresholds.py
Evaluates screening performance across thresholds (75% - 98%) for three rules:
  1. Jaro-Winkler Only (jw_score >= threshold)
  2. Token Sort Ratio Only (tsr_score >= threshold)
  3. Hybrid OR Rule (max(jw_score, tsr_score) >= threshold)

Outputs:
  - outputs/threshold_tuning_results.csv   (full metrics table)
  - outputs/threshold_tradeoff_curve.png   (Recall vs. False Positive Alert Volume)
  - outputs/failure_mode_breakdown.png     (False Negatives by mutation type at 88%)
"""

import sqlite3
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "screening.db"
OUTPUT_DIR = BASE_DIR / "outputs"

THRESHOLDS = list(range(75, 99))  # 75% to 98% in 1% increments
MINUTES_PER_ALERT = 3.0           # Operational assumption: 3 mins per L1 alert review
FAILURE_ANALYSIS_THRESHOLD = 88   # Operating point for the mutation breakdown chart


# ---------------------------------------------------------------------------
# 2. Threshold Evaluation Logic
# ---------------------------------------------------------------------------
def evaluate_thresholds(
    customers_df: pd.DataFrame, alerts_df: pd.DataFrame
) -> pd.DataFrame:
    """Computes TP, FN, Recall, FP Alert Volume, and Analyst Hours across thresholds."""
    total_true_matches = int((customers_df["is_true_match"] == 1).sum())

    # Join alerts with ground-truth customer labels
    merged = alerts_df.merge(
        customers_df[["customer_id", "is_true_match", "source_ent_num", "mutation_type"]],
        on="customer_id",
        how="left",
    )

    # A True Hit occurs only when a true-match customer flags their actual OFAC ent_num
    merged["is_exact_true_hit"] = (
        (merged["is_true_match"] == 1)
        & (merged["matched_ent_num"] == merged["source_ent_num"])
    )

    # Hybrid score: flags if EITHER Jaro-Winkler or Token Sort Ratio meets the threshold
    merged["hybrid_score"] = merged[["jw_score", "tsr_score"]].max(axis=1)

    strategies = {
        "Jaro-Winkler": "jw_score",
        "Token Sort Ratio": "tsr_score",
        "Hybrid (OR)": "hybrid_score",
    }

    results = []
    for strategy_name, score_col in strategies.items():
        for thresh in THRESHOLDS:
            flagged = merged[merged[score_col] >= thresh]

            tp = int(flagged.loc[flagged["is_exact_true_hit"], "customer_id"].nunique())
            fn = total_true_matches - tp
            fp_alerts = int((~flagged["is_exact_true_hit"]).sum())
            total_alerts = len(flagged)
            recall_pct = round((tp / total_true_matches) * 100.0, 2)
            est_hours = round((total_alerts * MINUTES_PER_ALERT) / 60.0, 1)

            results.append({
                "strategy": strategy_name,
                "threshold": thresh,
                "tp": tp,
                "fn": fn,
                "recall_pct": recall_pct,
                "fp_alerts": fp_alerts,
                "total_alerts": total_alerts,
                "est_analyst_hours": est_hours,
            })

    return pd.DataFrame(results), merged


# ---------------------------------------------------------------------------
# 3. Chart 1: Threshold Trade-off Curve (Recall vs. False Positive Volume)
# ---------------------------------------------------------------------------
def plot_tradeoff_curve(results_df: pd.DataFrame, save_path: Path) -> None:
    """Plots Recall (%) and False Positive Alert Volume across thresholds."""
    fig, ax1 = plt.subplots(figsize=(11, 6))

    colors = {
        "Jaro-Winkler": "#1f77b4",
        "Token Sort Ratio": "#ff7f0e",
        "Hybrid (OR)": "#2ca02c",
    }

    # Left Y-Axis: Recall (%)
    ax1.set_xlabel("Matching Score Threshold (%)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Recall / Detection Rate (%)", fontsize=11, fontweight="bold", color="#222222")
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.4)

    for strategy, color in colors.items():
        subset = results_df[results_df["strategy"] == strategy]
        ax1.plot(
            subset["threshold"],
            subset["recall_pct"],
            label=f"{strategy} — Recall (%)",
            color=color,
            linewidth=2.4,
            marker="o",
            markersize=4,
        )

    # Right Y-Axis: False Positive Alerts (log scale so 100 vs 100,000 is readable)
    ax2 = ax1.twinx()
    ax2.set_ylabel(
        "False Positive Alert Volume (Log Scale)",
        fontsize=11,
        fontweight="bold",
        color="#b22222",
    )
    ax2.set_yscale("log")

    for strategy, color in colors.items():
        subset = results_df[results_df["strategy"] == strategy]
        # Replace 0 with 0.5 only for log-scale plotting stability
        fp_vals = subset["fp_alerts"].replace(0, 0.5)
        ax2.plot(
            subset["threshold"],
            fp_vals,
            label=f"{strategy} — FP Alerts",
            color=color,
            linewidth=1.6,
            linestyle="--",
            alpha=0.75,
        )

    # Combine legends from both axes
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="lower left",
        fontsize=9,
        framealpha=0.9,
    )

    plt.title(
        "Sanctions Screening Threshold Tuning: Recall vs. False Positive Volume",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# 4. Chart 2: Failure Mode Breakdown (False Negatives by Mutation Type)
# ---------------------------------------------------------------------------
def plot_failure_modes(
    customers_df: pd.DataFrame, merged_alerts: pd.DataFrame, threshold: int, save_path: Path
) -> None:
    """Shows which obfuscation types caused False Negatives at the chosen threshold."""
    true_customers = customers_df[customers_df["is_true_match"] == 1].copy()
    mutation_types = sorted(true_customers["mutation_type"].unique())

    strategies = {
        "Jaro-Winkler": "jw_score",
        "Token Sort Ratio": "tsr_score",
        "Hybrid (OR)": "hybrid_score",
    }

    fn_counts = {s: [] for s in strategies}

    for strategy_name, score_col in strategies.items():
        caught_ids = set(
            merged_alerts.loc[
                (merged_alerts["is_exact_true_hit"]) & (merged_alerts[score_col] >= threshold),
                "customer_id",
            ]
        )
        missed = true_customers[~true_customers["customer_id"].isin(caught_ids)]
        counts = missed["mutation_type"].value_counts()

        for m_type in mutation_types:
            fn_counts[strategy_name].append(int(counts.get(m_type, 0)))

    # Grouped bar chart
    x = np.arange(len(mutation_types))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars1 = ax.bar(x - width, fn_counts["Jaro-Winkler"], width, label="Jaro-Winkler", color="#1f77b4")
    bars2 = ax.bar(x, fn_counts["Token Sort Ratio"], width, label="Token Sort Ratio", color="#ff7f0e")
    bars3 = ax.bar(x + width, fn_counts["Hybrid (OR)"], width, label="Hybrid (OR)", color="#2ca02c")

    # Add count labels above each bar
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{h}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(mutation_types, fontsize=10, fontweight="bold")
    ax.set_ylabel("Missed True Matches (False Negatives)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"False Negative Breakdown by Obfuscation Type (Threshold = {threshold}%)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run scripts 01-03 first.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        customers_df = pd.read_sql_query("SELECT * FROM customers;", conn)
        alerts_df = pd.read_sql_query("SELECT * FROM screening_alerts;", conn)

    print("Evaluating thresholds from 75% to 98%...")
    results_df, merged_alerts = evaluate_thresholds(customers_df, alerts_df)

    # Save full results table
    csv_path = OUTPUT_DIR / "threshold_tuning_results.csv"
    results_df.to_csv(csv_path, index=False)

    # Generate charts
    tradeoff_path = OUTPUT_DIR / "threshold_tradeoff_curve.png"
    failure_path = OUTPUT_DIR / "failure_mode_breakdown.png"
    plot_tradeoff_curve(results_df, tradeoff_path)
    plot_failure_modes(customers_df, merged_alerts, FAILURE_ANALYSIS_THRESHOLD, failure_path)

    # Print executive summary table for key operating points
    key_thresholds = [80, 84, 86, 88, 90, 92, 95]
    summary = results_df[results_df["threshold"].isin(key_thresholds)]

    print("\nExecutive Summary — Key Operating Points:")
    print(
        summary.to_string(
            index=False,
            columns=[
                "strategy", "threshold", "tp", "fn",
                "recall_pct", "fp_alerts", "est_analyst_hours"
            ],
        )
    )

    print("\nOutputs saved:")
    print(f"  CSV   : {csv_path}")
    print(f"  Chart : {tradeoff_path}")
    print(f"  Chart : {failure_path}")


if __name__ == "__main__":
    main()