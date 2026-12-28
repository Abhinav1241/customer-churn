-- Cleaning, one step per table so that every step can be counted.
-- Input: table raw_sales (both Excel sheets stacked, columns renamed).
-- $product_regex is the pattern a real product code matches.

-- Step 1: drop rows that are exact copies (this also removes the December 2010
-- rows that appear in both sheets).
CREATE OR REPLACE TABLE deduplicated AS
SELECT DISTINCT invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
FROM raw_sales;

-- Step 2: without a customer ID we cannot follow anyone over time.
CREATE OR REPLACE TABLE with_customer AS
SELECT *
FROM deduplicated
WHERE customer_id IS NOT NULL;

-- Step 3: cancellations (invoice starts with C) are kept apart. They are used as
-- a feature but they are not purchases.
CREATE OR REPLACE TABLE cancellations AS
SELECT customer_id, invoice, invoice_date, stock_code, ABS(quantity * price) AS amount
FROM with_customer
WHERE invoice LIKE 'C%'
  AND regexp_matches(stock_code, getvariable('product_regex'));

CREATE OR REPLACE TABLE not_cancelled AS
SELECT *
FROM with_customer
WHERE invoice NOT LIKE 'C%';

-- Step 4: a purchase has a positive quantity and a positive price...
CREATE OR REPLACE TABLE positive_rows AS
SELECT *
FROM not_cancelled
WHERE quantity > 0 AND price > 0;

-- Step 5: ...and a real product code.
CREATE OR REPLACE TABLE purchases AS
SELECT customer_id, invoice, invoice_date, stock_code, quantity, price,
       quantity * price AS amount, country
FROM positive_rows
WHERE regexp_matches(stock_code, getvariable('product_regex'));

CREATE OR REPLACE TABLE excluded_codes AS
SELECT stock_code, MIN(description) AS description, COUNT(*) AS n_rows
FROM positive_rows
WHERE NOT regexp_matches(stock_code, getvariable('product_regex'))
GROUP BY stock_code
ORDER BY n_rows DESC, stock_code;
