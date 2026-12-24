# Omnichannel Customer Churn & Marketing ROI Engine

A telecom portfolio is losing about one customer in four, and almost all of that loss sits on month-to-month contracts. This project builds a single path from a SQLite warehouse to scored accounts, audited SQL, a Power BI extract, and a Streamlit app a retention lead can filter, export, and use live in an interview.

The business question is straightforward: **which customers put annual revenue at risk, which acquisition channels earn their spend, and what should a save desk do about a specific account right now?**

The dataset is synthetic (15,000 customers, random seed 42) and is shaped like a real omnichannel book: contract, tenure, support load, region, and the campaign that acquired the customer.

## System architecture

```mermaid
flowchart LR
    gen["src/1_generate_data.py"] --> db[("data/churn.db")]
    db --> sql["src/2_run_sql_checks.py"]
    sqlfile["sql/2_business_queries.sql"] --> sql
    sql --> insights["data/sql_insights_summary.csv"]
    db --> train["src/3_train_model.py"]
    train --> model["models/churn_model.pkl"]
    train --> export["data/powerbi_export.csv"]
    export --> app["app.py Streamlit"]
    model --> app
    insights --> app
    db --> app
    export --> pbi["Power BI"]
```

| Stage | What it does | Output |
| --- | --- | --- |
| Generate | Builds customers and one acquisition campaign each, imputes missing `total_charges`, writes SQLite | `data/churn.db` |
| SQL | Runs five business queries: KPIs, RFM, channel ROI, regional drivers, retention priority list | `data/sql_insights_summary.csv` |
| Model | Engineers CLV, average charge, and ROAS, fits a classifier, scores every customer | `models/churn_model.pkl`, `data/powerbi_export.csv` |
| App | Executive filters, channel comparison, SQL extracts, live scorer | `streamlit run app.py` |
| Power BI | Executive dashboard on the scored extract | `dashboard/dashboard_preview.png` |

### Folder structure

```text
Deloitte-churn-project/
├── app.py                          # Streamlit dashboard
├── requirements.txt
├── README.md
├── data/
│   ├── churn.db                    # customers + marketing_campaigns
│   ├── powerbi_export.csv          # 15,000 scored customers
│   └── sql_insights_summary.csv    # five SQL result sets, stacked
├── models/
│   └── churn_model.pkl             # sklearn Pipeline
├── sql/
│   └── 2_business_queries.sql
├── src/
│   ├── 1_generate_data.py
│   ├── 2_run_sql_checks.py
│   └── 3_train_model.py
└── dashboard/
    └── dashboard_preview.png       # Power BI export (see below)
```

## Key business findings

All figures below are computed from `data/powerbi_export.csv` (15,000 scored customers).

**The book is leaking through flexible contracts, not through a single region or channel.**

| Metric | Value |
| --- | --- |
| Customers | 15,000 |
| Observed churn | 24.71% (3,707 customers) |
| Realized annual revenue lost | $3,142,062 (churned monthly charges × 12) |
| Model annual revenue at risk | $3,128,355 (monthly charges × 12 × churn probability) |
| High-risk customers (probability ≥ 50%) | 1,811, of which 647 are still active |
| High-risk annual revenue at risk | $928,275 |

Contract is the split that matters:

| Contract | Customers | Observed churn |
| --- | --- | --- |
| Month-to-Month | 8,195 | 37.23% |
| One Year | 3,812 | 13.35% |
| Two Year | 2,993 | 4.91% |

Month-to-month customers are 3,051 of the 3,707 churned accounts (**82.3%** of all churn). Moving a high-risk month-to-month account onto a term deal is the clearest commercial lever in the file.

Model-weighted annual revenue at risk is spread evenly across regions, so a regional blitz is the wrong first move:

| Region | Annual revenue at risk |
| --- | --- |
| North | $803,951 |
| East | $803,095 |
| West | $770,751 |
| South | $750,558 |

**Acquisition quality and later churn are different problems.** Channel churn sits in a tight band (about 24.0% to 25.4%). Return on ad spend does not:

| Channel | Customers | ROAS | Conversion | Churn |
| --- | --- | --- | --- | --- |
| Email | 2,968 | 13.94× | 38.2% | 25.3% |
| Referral | 1,788 | 9.16× | 58.3% | 25.4% |
| Social Media | 3,337 | 3.25× | 30.7% | 24.0% |
| Search Ads | 4,212 | 2.23× | 45.7% | 24.9% |
| Display Ads | 2,695 | 2.16× | 25.1% | 24.1% |

ROAS is total campaign revenue divided by total acquisition spend. Portfolio ROAS is **3.44×**. Email and Referral fund the book. Search is the largest spend pool and converts well, but it returns about $2.23 per dollar. Display is the weak channel on both conversion and ROAS. Because post-acquisition churn is flat across channels, media mix should be optimized for ROAS and conversion, while the save desk should be optimized for contract, tickets, and tenure.

## Model performance

`models/churn_model.pkl` is a scikit-learn `Pipeline`: one-hot encoding for gender, region, contract, and channel, then `GradientBoostingClassifier` (200 trees, learning rate 0.08, max depth 3, seed 42). Training uses XGBoost when that package is installed and this gradient-boosting model otherwise. The saved file does not need XGBoost.

Holdout is a 20% stratified split (`random_state=42`), scored at a 0.50 cutoff:

| Metric | Holdout |
| --- | --- |
| ROC-AUC | 0.753 |
| Accuracy | 76.4% |
| Precision | 54.6% |
| Recall | 25.5% |
| F1 | 0.348 |

The useful output is the probability, not the 0.50 hard label. AUC of 0.75 means the score ranks likely leavers above stayers. Recall at 0.50 is modest because the base rate is 24.7%, so the app also flags Medium risk at 25% and uses the probability itself for revenue at risk.

Top drivers by model importance:

| Rank | Feature | Importance |
| --- | --- | --- |
| 1 | Month-to-Month contract | 0.428 |
| 2 | Support tickets | 0.164 |
| 3 | Tenure (months) | 0.159 |
| 4 | Acquisition cost | 0.040 |
| 5 | Average charge per month | 0.034 |

Risk tiers written to the export match the app: **High ≥ 50%**, **Medium ≥ 25%**, otherwise **Low**.

## Run the pipeline locally

Use Python 3.10+ from the project root.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the four steps in order. Each script reads and writes paths relative to the project root.

```bash
python src/1_generate_data.py
python src/2_run_sql_checks.py
python src/3_train_model.py
streamlit run app.py
```

1. `1_generate_data.py` rebuilds `data/churn.db` (15,000 customers and 15,000 campaigns).
2. `2_run_sql_checks.py` executes `sql/2_business_queries.sql` and writes `data/sql_insights_summary.csv`.
3. `3_train_model.py` fits the classifier, prints holdout metrics, and writes `models/churn_model.pkl` plus `data/powerbi_export.csv`.
4. `streamlit run app.py` opens the dashboard.

The app caches the CSV export, the SQL summary, the SQLite table counts, and the model. Sidebar filters (region, contract, channel, risk tier) apply to the executive KPIs, both overview charts, the channel comparison, and the high-risk download. The SQL section stays on the full warehouse extract, because those queries were already aggregated. The simulator scores one profile with the saved pipeline. Click **Predict Churn Risk** to see churn probability, the risk-tier badge, estimated annual revenue at risk, and retention actions.

`requirements.txt` pins Streamlit, pandas, numpy, scikit-learn, Plotly, and joblib. The pickle was created with scikit-learn 1.7.2, so keep that pin when you deploy to Streamlit Cloud. Do not add XGBoost unless you retrain and the log prints `Using XGBClassifier`.

## Power BI Executive Dashboard

Connect Power BI to `data/powerbi_export.csv`. The extract already carries churn probability, risk tier, revenue at risk, contract, region, channel, ROAS, and the customer attributes used in the model. Build the executive page from those fields: portfolio KPIs, churn by contract, and revenue at risk by region.

The published page preview lives here:

![Power BI executive dashboard](dashboard/dashboard_preview.png)

Drop the exported dashboard image at `dashboard/dashboard_preview.png` so the preview above renders on GitHub.
