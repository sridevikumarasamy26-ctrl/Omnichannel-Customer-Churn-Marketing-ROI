-- Business questions for data/churn.db (SQLite).
--
-- Tables
--   customers            one row per customer (churn is 1 = lost, 0 = retained)
--   marketing_campaigns  one acquisition campaign per customer (customer_id FK)
--
-- The runner in src/2_run_sql_checks.py splits this file on lines of the form
-- "-- === QUERY N: Title ===". Each block below is a single SELECT.
--
-- Metric notes used throughout
--   monthly revenue lost / at risk  SUM of monthly_charges for churned customers
--   annual revenue lost / at risk   monthly figure x 12 (run-rate, not billed history)
--   churn rate %                    100 * churned customers / customers in the group
--   ROAS                            campaign_revenue / acquisition_cost


-- === QUERY 1: Executive KPIs & Revenue at Risk ===
-- Grain: one total row ("All Contracts") plus one row per contract_type.
-- Answers how many customers we have, how many left, the churn rate, and the
-- monthly and annual revenue those churned accounts no longer contribute.
-- SUM() OVER spreads each contract's share of monthly revenue lost without
-- double-counting the total row.

WITH base AS (
    SELECT
        contract_type,
        churn,
        monthly_charges,
        monthly_charges * 12.0 AS annual_charges
    FROM customers
),
by_contract AS (
    SELECT
        contract_type,
        COUNT(*) AS total_customers,
        SUM(churn) AS churned_customers,
        ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate_pct,
        ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 2) AS monthly_revenue_lost,
        ROUND(SUM(CASE WHEN churn = 1 THEN annual_charges ELSE 0 END), 2) AS annual_revenue_lost
    FROM base
    GROUP BY contract_type
),
overall AS (
    SELECT
        'All Contracts' AS contract_type,
        SUM(total_customers) AS total_customers,
        SUM(churned_customers) AS churned_customers,
        ROUND(100.0 * SUM(churned_customers) / SUM(total_customers), 2) AS churn_rate_pct,
        ROUND(SUM(monthly_revenue_lost), 2) AS monthly_revenue_lost,
        ROUND(SUM(annual_revenue_lost), 2) AS annual_revenue_lost
    FROM by_contract
),
combined AS (
    SELECT 0 AS sort_key, contract_type, total_customers, churned_customers,
           churn_rate_pct, monthly_revenue_lost, annual_revenue_lost
    FROM overall
    UNION ALL
    SELECT 1 AS sort_key, contract_type, total_customers, churned_customers,
           churn_rate_pct, monthly_revenue_lost, annual_revenue_lost
    FROM by_contract
)
SELECT
    contract_type,
    total_customers,
    churned_customers,
    churn_rate_pct,
    monthly_revenue_lost,
    annual_revenue_lost,
    CASE
        WHEN sort_key = 0 THEN 100.0
        ELSE ROUND(
            100.0 * monthly_revenue_lost
            / SUM(CASE WHEN sort_key = 1 THEN monthly_revenue_lost END) OVER (),
            2
        )
    END AS pct_of_monthly_revenue_lost
FROM combined
ORDER BY sort_key, monthly_revenue_lost DESC;


-- === QUERY 2: RFM Customer Segmentation ===
-- Recency  = last_purchase_days_ago (fewer days is better)
-- Frequency proxy = tenure_months (longer tenure stands in for repeat usage)
-- Monetary = total_charges (higher lifetime spend is better)
--
-- NTILE(4) cuts each metric into quartiles. Scores are oriented so 4 is the
-- best quartile and 1 is the worst:
--   Champions    recent, long-tenured, and high-spend
--   Loyal        long-tenured high-spenders who are no longer recent
--   At-Risk      high spenders who are stale and short-tenured
--   Hibernating  everyone else (low spend and/or low engagement)
-- Churn rate is reported per segment against the portfolio churn rate.

WITH rfm_scores AS (
    SELECT
        customer_id,
        churn,
        last_purchase_days_ago,
        tenure_months,
        total_charges,
        5 - NTILE(4) OVER (ORDER BY last_purchase_days_ago ASC) AS r_score,
        NTILE(4) OVER (ORDER BY tenure_months ASC) AS f_score,
        NTILE(4) OVER (ORDER BY total_charges ASC) AS m_score
    FROM customers
),
segmented AS (
    SELECT
        churn,
        last_purchase_days_ago,
        tenure_months,
        total_charges,
        CASE
            WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN 'Champions'
            WHEN r_score <= 2 AND f_score >= 3 AND m_score >= 3 THEN 'Loyal'
            WHEN r_score <= 2 AND f_score <= 2 AND m_score >= 3 THEN 'At-Risk'
            ELSE 'Hibernating'
        END AS segment
    FROM rfm_scores
)
SELECT
    segment,
    COUNT(*) AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_base,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
    ROUND(
        100.0 * SUM(SUM(churn)) OVER () / SUM(COUNT(*)) OVER (),
        2
    ) AS overall_churn_rate_pct,
    ROUND(AVG(last_purchase_days_ago), 1) AS avg_recency_days,
    ROUND(AVG(tenure_months), 1) AS avg_tenure_months,
    ROUND(AVG(total_charges), 2) AS avg_total_charges,
    ROUND(SUM(CASE WHEN churn = 1 THEN total_charges ELSE 0 END), 2) AS churned_lifetime_charges
FROM segmented
GROUP BY segment
ORDER BY
    CASE segment
        WHEN 'Champions' THEN 1
        WHEN 'Loyal' THEN 2
        WHEN 'At-Risk' THEN 3
        ELSE 4
    END;


-- === QUERY 3: Marketing Channel ROI & ROAS ===
-- Grain: one row per acquisition channel.
-- Joins each campaign to the customer it acquired so conversion economics and
-- later churn sit on the same row.
--   total_spend            SUM(acquisition_cost)
--   conversion_rate_pct    100 * conversions / campaigns
--   total_campaign_revenue SUM(campaign_revenue)  (0 when the lead did not convert)
--   roas                   total_campaign_revenue / total_spend
--   churn_rate_pct         churn among customers attributed to the channel
-- SUM() OVER gives each channel's share of media spend.

WITH channel_performance AS (
    SELECT
        mc.channel,
        COUNT(*) AS campaigns,
        SUM(mc.converted) AS conversions,
        ROUND(100.0 * SUM(mc.converted) / COUNT(*), 2) AS conversion_rate_pct,
        ROUND(SUM(mc.acquisition_cost), 2) AS total_spend,
        ROUND(SUM(mc.campaign_revenue), 2) AS total_campaign_revenue,
        ROUND(
            SUM(mc.campaign_revenue) / NULLIF(SUM(mc.acquisition_cost), 0),
            2
        ) AS roas,
        SUM(c.churn) AS churned_customers,
        ROUND(100.0 * AVG(c.churn), 2) AS churn_rate_pct
    FROM marketing_campaigns AS mc
    INNER JOIN customers AS c
        ON c.customer_id = mc.customer_id
    GROUP BY mc.channel
)
SELECT
    channel,
    campaigns,
    conversions,
    conversion_rate_pct,
    total_spend,
    total_campaign_revenue,
    roas,
    churned_customers,
    churn_rate_pct,
    ROUND(100.0 * total_spend / SUM(total_spend) OVER (), 2) AS spend_share_pct
FROM channel_performance
ORDER BY roas DESC;


-- === QUERY 4: Regional Performance & Top Churn Drivers ===
-- Grain: one row per region.
-- RANK() orders regions by monthly revenue at risk (1 = largest dollars lost).
-- SUM() OVER shows what share of company-wide revenue at risk each region holds.
-- Retained vs churned averages for support tickets and monthly charges show
-- whether service load and price separate leavers from stayers in that region.
-- Gaps are churned minus retained: a positive ticket gap means leavers opened
-- more tickets; a positive charge gap means leavers paid more per month.

WITH regional AS (
    SELECT
        region,
        COUNT(*) AS total_customers,
        SUM(churn) AS churned_customers,
        ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
        ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 2) AS monthly_revenue_at_risk,
        ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges * 12 ELSE 0 END), 2) AS annual_revenue_at_risk,
        ROUND(AVG(CASE WHEN churn = 0 THEN support_tickets END), 2) AS avg_tickets_retained,
        ROUND(AVG(CASE WHEN churn = 1 THEN support_tickets END), 2) AS avg_tickets_churned,
        ROUND(AVG(CASE WHEN churn = 0 THEN monthly_charges END), 2) AS avg_monthly_charges_retained,
        ROUND(AVG(CASE WHEN churn = 1 THEN monthly_charges END), 2) AS avg_monthly_charges_churned
    FROM customers
    GROUP BY region
)
SELECT
    RANK() OVER (ORDER BY monthly_revenue_at_risk DESC) AS revenue_risk_rank,
    region,
    total_customers,
    churned_customers,
    churn_rate_pct,
    monthly_revenue_at_risk,
    annual_revenue_at_risk,
    ROUND(
        100.0 * monthly_revenue_at_risk / SUM(monthly_revenue_at_risk) OVER (),
        2
    ) AS pct_of_revenue_at_risk,
    avg_tickets_retained,
    avg_tickets_churned,
    ROUND(avg_tickets_churned - avg_tickets_retained, 2) AS ticket_gap_churned_minus_retained,
    avg_monthly_charges_retained,
    avg_monthly_charges_churned,
    ROUND(avg_monthly_charges_churned - avg_monthly_charges_retained, 2) AS charge_gap_churned_minus_retained
FROM regional
ORDER BY revenue_risk_rank;


-- === QUERY 5: High-Value Retention Priority List ===
-- Population: customers who are still active (churn = 0).
-- NTILE(5) on total_charges DESC puts the highest-spending fifth in quintile 1
-- (the top 20% of active spend).
-- Keep a customer from that fifth only when they also show a retention risk:
--   4 or more support tickets, or a Month-to-Month contract (or both).
-- RANK() numbers the list from the largest lifetime spend downward so outreach
-- can start at the top of the file.

WITH active_customers AS (
    SELECT
        customer_id,
        region,
        contract_type,
        tenure_months,
        monthly_charges,
        total_charges,
        support_tickets,
        last_purchase_days_ago,
        NTILE(5) OVER (ORDER BY total_charges DESC) AS spend_quintile
    FROM customers
    WHERE churn = 0
),
priority_list AS (
    SELECT
        customer_id,
        region,
        contract_type,
        tenure_months,
        monthly_charges,
        total_charges,
        support_tickets,
        last_purchase_days_ago
    FROM active_customers
    WHERE spend_quintile = 1
      AND (
            support_tickets >= 4
            OR contract_type = 'Month-to-Month'
      )
)
SELECT
    RANK() OVER (ORDER BY total_charges DESC) AS spend_rank,
    customer_id,
    region,
    contract_type,
    tenure_months,
    monthly_charges,
    total_charges,
    support_tickets,
    last_purchase_days_ago,
    CASE
        WHEN support_tickets >= 4 AND contract_type = 'Month-to-Month'
            THEN 'High tickets and Month-to-Month'
        WHEN support_tickets >= 4
            THEN 'High support tickets'
        ELSE 'Month-to-Month contract'
    END AS priority_reason
FROM priority_list
ORDER BY total_charges DESC;
