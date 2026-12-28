-- One row of features per eligible customer at one cutoff date.
-- Inputs: tables purchases and cancellations.
-- Parameters: $cutoff (date), $history_days (integer).
-- Only rows dated before the cutoff are ever read, so nothing leaks from the future.

WITH history AS (
    SELECT *, CAST(invoice_date AS DATE) AS day
    FROM purchases
    WHERE invoice_date <  CAST($cutoff AS TIMESTAMP)
      AND invoice_date >= CAST($cutoff AS TIMESTAMP) - to_days($history_days)
),

-- An "order" is one day on which the customer bought something.
order_days AS (
    SELECT customer_id, day, SUM(amount) AS spend
    FROM history
    GROUP BY customer_id, day
),

gaps AS (
    SELECT customer_id,
           date_diff('day', LAG(day) OVER (PARTITION BY customer_id ORDER BY day), day) AS gap
    FROM order_days
),

gap_stats AS (
    SELECT customer_id, AVG(gap) AS avg_gap_days, STDDEV_SAMP(gap) AS std_gap_days
    FROM gaps
    GROUP BY customer_id
),

order_stats AS (
    SELECT customer_id,
           date_diff('day', MAX(day), CAST($cutoff AS DATE))                       AS recency_days,
           COUNT(*)                                                                AS n_orders,
           SUM(spend)                                                              AS total_spend,
           COALESCE(SUM(spend) FILTER (WHERE day >= CAST($cutoff AS DATE) - 90), 0) AS spend_last_90,
           COALESCE(SUM(spend) FILTER (WHERE day <  CAST($cutoff AS DATE) - 90), 0) AS spend_prev_90,
           COUNT(*) FILTER (WHERE day >= CAST($cutoff AS DATE) - 90)               AS orders_last_90,
           COUNT(*) FILTER (WHERE day <  CAST($cutoff AS DATE) - 90)               AS orders_prev_90
    FROM order_days
    GROUP BY customer_id
),

item_stats AS (
    SELECT customer_id,
           SUM(quantity)                     AS units,
           COUNT(DISTINCT stock_code)        AS n_products,
           arg_max(country, invoice_date)    AS country
    FROM history
    GROUP BY customer_id
),

cancel_stats AS (
    SELECT customer_id,
           COUNT(DISTINCT invoice) AS n_cancellations,
           SUM(amount)             AS cancelled_value
    FROM cancellations
    WHERE invoice_date <  CAST($cutoff AS TIMESTAMP)
      AND invoice_date >= CAST($cutoff AS TIMESTAMP) - to_days($history_days)
    GROUP BY customer_id
)

SELECT
    o.customer_id,
    CAST($cutoff AS DATE)                                  AS cutoff,
    o.recency_days,
    o.n_orders,
    o.total_spend,
    o.total_spend / o.n_orders                             AS avg_order_value,
    i.units,
    i.n_products,
    g.avg_gap_days,                                        -- empty for one-order customers
    g.std_gap_days,                                        -- needs at least three orders
    o.recency_days / g.avg_gap_days                        AS lateness_ratio,
    CAST(o.n_orders = 1 AS INTEGER)                        AS is_single_order,
    o.spend_last_90,
    -- change between the two 90-day halves, from -1 (stopped) to +1 (all recent);
    -- computed from the two amounts, both of which are never negative
    (o.spend_last_90 - o.spend_prev_90)
        / NULLIF(o.spend_last_90 + o.spend_prev_90, 0)     AS spend_change,
    o.orders_last_90,
    o.orders_last_90 - o.orders_prev_90                    AS orders_change,
    COALESCE(c.n_cancellations, 0)                         AS n_cancellations,
    COALESCE(c.cancelled_value, 0) / o.total_spend         AS cancelled_share,
    CAST(i.country = 'United Kingdom' AS INTEGER)          AS is_uk
FROM order_stats AS o
JOIN item_stats AS i USING (customer_id)
JOIN gap_stats  AS g USING (customer_id)
LEFT JOIN cancel_stats AS c USING (customer_id)
ORDER BY o.customer_id
