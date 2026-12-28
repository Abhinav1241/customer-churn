-- Churn label for every eligible customer at one cutoff date.
-- Eligible: bought at least once in the $history_days before the cutoff.
-- Churned = 1: no purchase from the cutoff (included) up to cutoff + $churn_days (excluded).

WITH eligible AS (
    SELECT DISTINCT customer_id
    FROM purchases
    WHERE invoice_date <  CAST($cutoff AS TIMESTAMP)
      AND invoice_date >= CAST($cutoff AS TIMESTAMP) - to_days($history_days)
),

came_back AS (
    SELECT DISTINCT customer_id
    FROM purchases
    WHERE invoice_date >= CAST($cutoff AS TIMESTAMP)
      AND invoice_date <  CAST($cutoff AS TIMESTAMP) + to_days($churn_days)
)

SELECT e.customer_id,
       CAST($cutoff AS DATE)                      AS cutoff,
       CAST(b.customer_id IS NULL AS INTEGER)     AS churned
FROM eligible AS e
LEFT JOIN came_back AS b USING (customer_id)
ORDER BY e.customer_id
