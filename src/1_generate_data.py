"""Generate a synthetic telecom churn dataset and store it in SQLite.

Uses only pandas, numpy, and sqlite3. Random seed is 42.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 15_000
TARGET_CHURN_RATE = 0.24
MISSING_TOTAL_CHARGES_RATE = 0.02

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "churn.db"


def _churn_score(contract_type, tenure_months, support_tickets):
    """Higher score means higher churn: month-to-month, short tenure, many tickets."""
    contract_score = np.select(
        [
            contract_type == "Month-to-Month",
            contract_type == "One Year",
            contract_type == "Two Year",
        ],
        [1.6, 0.15, -0.9],
        default=0.0,
    )
    tenure_score = (72 - tenure_months) / 71 * 1.7
    ticket_score = support_tickets / 8 * 1.5
    return contract_score + tenure_score + ticket_score


def _intercept_for_target_rate(score, target_rate):
    """Find a logit intercept whose mean predicted probability equals target_rate."""
    lo, hi = -12.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        mean_prob = np.mean(1 / (1 + np.exp(-(score + mid))))
        if mean_prob > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _impute_total_charges(total_charges, tenure_months, monthly_charges, rng):
    """Blank ~2% of total_charges, then impute and log the cleanup."""
    total_charges = total_charges.astype(float).copy()
    n_missing = int(round(len(total_charges) * MISSING_TOTAL_CHARGES_RATE))
    missing_idx = rng.choice(len(total_charges), size=n_missing, replace=False)
    total_charges[missing_idx] = np.nan

    n_missing_found = int(np.isnan(total_charges).sum())
    print(
        f"total_charges: found {n_missing_found} missing values "
        f"({n_missing_found / len(total_charges):.2%}) before cleaning"
    )

    imputed = np.round(tenure_months * monthly_charges, 2)
    cleaned = np.round(np.where(np.isnan(total_charges), imputed, total_charges), 2)
    print(
        f"total_charges: imputed {n_missing_found} missing values "
        f"with tenure_months * monthly_charges"
    )
    return cleaned


def build_customers(rng):
    customer_id = [f"CUST_{i:05d}" for i in range(1, N_CUSTOMERS + 1)]
    gender = rng.choice(["Female", "Male"], size=N_CUSTOMERS)
    age = rng.integers(18, 81, size=N_CUSTOMERS)
    region = rng.choice(["North", "South", "East", "West"], size=N_CUSTOMERS)
    tenure_months = rng.integers(1, 73, size=N_CUSTOMERS)
    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=N_CUSTOMERS,
        p=[0.55, 0.25, 0.20],
    )
    monthly_charges = np.round(rng.uniform(20, 120, size=N_CUSTOMERS), 2)
    raw_total = np.round(
        tenure_months * monthly_charges * rng.uniform(0.92, 1.08, size=N_CUSTOMERS),
        2,
    )
    total_charges = _impute_total_charges(raw_total, tenure_months, monthly_charges, rng)
    support_tickets = rng.integers(0, 9, size=N_CUSTOMERS)
    last_purchase_days_ago = rng.integers(1, 366, size=N_CUSTOMERS)

    score = _churn_score(contract_type, tenure_months, support_tickets)
    intercept = _intercept_for_target_rate(score, TARGET_CHURN_RATE)
    churn_prob = 1 / (1 + np.exp(-(score + intercept)))
    churn = rng.binomial(1, churn_prob)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "gender": gender,
            "age": age,
            "region": region,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "last_purchase_days_ago": last_purchase_days_ago,
            "churn": churn,
        }
    )


def build_campaigns(customers, rng):
    channels = np.array(
        ["Search Ads", "Social Media", "Email", "Display Ads", "Referral"]
    )
    channel = rng.choice(
        channels,
        size=N_CUSTOMERS,
        p=[0.28, 0.22, 0.20, 0.18, 0.12],
    )
    cost_low = np.select(
        [
            channel == "Search Ads",
            channel == "Social Media",
            channel == "Email",
            channel == "Display Ads",
            channel == "Referral",
        ],
        [45, 18, 3, 22, 8],
        default=10,
    ).astype(float)
    cost_high = np.select(
        [
            channel == "Search Ads",
            channel == "Social Media",
            channel == "Email",
            channel == "Display Ads",
            channel == "Referral",
        ],
        [90, 45, 15, 55, 35],
        default=40,
    ).astype(float)
    acquisition_cost = np.round(rng.uniform(cost_low, cost_high), 2)

    convert_rate = np.select(
        [
            channel == "Search Ads",
            channel == "Social Media",
            channel == "Email",
            channel == "Display Ads",
            channel == "Referral",
        ],
        [0.46, 0.30, 0.38, 0.24, 0.58],
        default=0.3,
    )
    converted = rng.binomial(1, convert_rate)
    revenue_draw = np.round(
        customers["monthly_charges"].to_numpy() * rng.uniform(1.5, 8.0, size=N_CUSTOMERS),
        2,
    )
    campaign_revenue = np.where(converted == 1, revenue_draw, 0.0)

    return pd.DataFrame(
        {
            "campaign_id": [f"CAMP_{i:05d}" for i in range(1, N_CUSTOMERS + 1)],
            "customer_id": customers["customer_id"].to_numpy(),
            "channel": channel,
            "acquisition_cost": acquisition_cost,
            "converted": converted,
            "campaign_revenue": campaign_revenue,
        }
    )


def save_database(customers, campaigns):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY,
                gender TEXT NOT NULL,
                age INTEGER NOT NULL,
                region TEXT NOT NULL,
                tenure_months INTEGER NOT NULL,
                contract_type TEXT NOT NULL,
                monthly_charges REAL NOT NULL,
                total_charges REAL NOT NULL,
                support_tickets INTEGER NOT NULL,
                last_purchase_days_ago INTEGER NOT NULL,
                churn INTEGER NOT NULL CHECK (churn IN (0, 1))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE marketing_campaigns (
                campaign_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                channel TEXT NOT NULL,
                acquisition_cost REAL NOT NULL,
                converted INTEGER NOT NULL CHECK (converted IN (0, 1)),
                campaign_revenue REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
            )
            """
        )
        customers.to_sql("customers", conn, if_exists="append", index=False)
        campaigns.to_sql("marketing_campaigns", conn, if_exists="append", index=False)

        customer_rows = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        campaign_rows = conn.execute(
            "SELECT COUNT(*) FROM marketing_campaigns"
        ).fetchone()[0]
        churn_rate = conn.execute("SELECT AVG(churn) FROM customers").fetchone()[0]
        conn.commit()
    finally:
        conn.close()

    print(f"customers rows: {customer_rows}")
    print(f"marketing_campaigns rows: {campaign_rows}")
    print(f"overall churn rate: {churn_rate:.2%}")


def main():
    rng = np.random.default_rng(SEED)
    customers = build_customers(rng)
    campaigns = build_campaigns(customers, rng)
    save_database(customers, campaigns)


if __name__ == "__main__":
    main()
