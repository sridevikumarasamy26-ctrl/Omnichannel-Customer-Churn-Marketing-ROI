"""Train a churn classifier and export scored customers for Power BI.

Loads customers and marketing_campaigns from data/churn.db, engineers CLV,
average charge, and ROAS features, and fits a classifier. Uses XGBoost when
it is installed, otherwise scikit-learn's GradientBoostingClassifier.

Writes:
  models/churn_model.pkl
  data/powerbi_export.csv
"""

import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
TEST_SIZE = 0.2
HIGH_RISK = 0.50
MEDIUM_RISK = 0.25

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "churn.db"
MODEL_PATH = ROOT / "models" / "churn_model.pkl"
EXPORT_PATH = ROOT / "data" / "powerbi_export.csv"

CATEGORICAL = ["gender", "region", "contract_type", "channel"]
NUMERIC = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "last_purchase_days_ago",
    "acquisition_cost",
    "converted",
    "campaign_revenue",
    "clv_estimate",
    "avg_charge_per_month",
    "roas",
]


def load_joined(conn):
    """Inner-join one campaign row onto each customer."""
    customers = pd.read_sql_query("SELECT * FROM customers", conn)
    campaigns = pd.read_sql_query("SELECT * FROM marketing_campaigns", conn)
    joined = customers.merge(campaigns, on="customer_id", how="inner", validate="1:1")
    print(f"Loaded {len(customers):,} customers and {len(campaigns):,} campaigns")
    print(f"Joined rows: {len(joined):,}")
    return joined


def engineer_features(frame):
    """Add CLV, average monthly charge, and ROAS. Zero denominators stay safe."""
    out = frame.copy()
    tenure = out["tenure_months"].to_numpy(dtype=float)
    cost = out["acquisition_cost"].to_numpy(dtype=float)

    out["clv_estimate"] = out["monthly_charges"] * out["tenure_months"]
    out["avg_charge_per_month"] = np.divide(
        out["total_charges"].to_numpy(dtype=float),
        tenure,
        out=np.zeros(len(out), dtype=float),
        where=tenure != 0,
    )
    out["roas"] = np.divide(
        out["campaign_revenue"].to_numpy(dtype=float),
        cost,
        out=np.zeros(len(out), dtype=float),
        where=cost != 0,
    )
    return out


def build_estimator():
    """Prefer XGBoost. Fall back to GradientBoosting so training never needs it."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("xgboost is not installed; using GradientBoostingClassifier")
        model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=3,
            random_state=SEED,
        )
        return model, "GradientBoostingClassifier"

    print("Using XGBClassifier")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )
    return model, "XGBClassifier"


def build_pipeline(estimator):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocess = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC),
            ("cat", encoder, CATEGORICAL),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", estimator),
        ]
    )


def risk_tier(probability):
    """High >= 0.50, Medium >= 0.25, otherwise Low."""
    return np.where(
        probability >= HIGH_RISK,
        "High",
        np.where(probability >= MEDIUM_RISK, "Medium", "Low"),
    )


def feature_importance(pipeline):
    """Return one-hot feature names and model importances, highest first."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    clean = [name.split("__", 1)[-1] for name in names]
    scores = pipeline.named_steps["model"].feature_importances_
    order = np.argsort(scores)[::-1]
    return [(clean[i], float(scores[i])) for i in order]


def print_metrics(y_true, y_pred, y_prob, ranked):
    print("=" * 72)
    print("Holdout evaluation (20% stratified test set)")
    print("-" * 72)
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-Score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print()
    print("Top 5 features driving churn")
    print("-" * 72)
    for rank, (name, score) in enumerate(ranked[:5], start=1):
        print(f"{rank}. {name:<32} {score:.4f}")
    print()


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    try:
        frame = engineer_features(load_joined(conn))
    finally:
        conn.close()

    if len(frame) != 15_000:
        raise ValueError(f"Expected 15,000 joined customers, found {len(frame):,}")

    features = frame[NUMERIC + CATEGORICAL]
    target = frame["churn"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=target,
    )
    print(
        f"Train rows: {len(x_train):,}  Test rows: {len(x_test):,}  "
        f"Train churn rate: {y_train.mean():.2%}  Test churn rate: {y_test.mean():.2%}"
    )

    estimator, model_name = build_estimator()
    pipeline = build_pipeline(estimator)
    pipeline.fit(x_train, y_train)

    test_prob = pipeline.predict_proba(x_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    ranked = feature_importance(pipeline)
    print_metrics(y_test, test_pred, test_prob, ranked)

    all_prob = pipeline.predict_proba(features)[:, 1]
    export = frame.copy()
    export["churn_probability"] = np.round(all_prob, 6)
    export["risk_tier"] = risk_tier(all_prob)
    export["revenue_at_risk"] = np.round(
        export["monthly_charges"] * 12 * export["churn_probability"], 2
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    export.to_csv(EXPORT_PATH, index=False)

    print("=" * 72)
    print(f"Model: {model_name}")
    print(f"Saved pipeline to {MODEL_PATH}")
    print(f"Saved {len(export):,} scored customers to {EXPORT_PATH}")
    print("Risk tier counts:")
    print(export["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).to_string())
    print(f"Total revenue at risk: {export['revenue_at_risk'].sum():,.2f}")


if __name__ == "__main__":
    main()
