# Study guide

For learning this project from the beginning. It assumes basic Python only. Every number here
is in `reports/metrics.json` or in the files under `app_data/`.

## 1. The project in plain English

A shop sells gifts online. Some customers stop buying. The shop can send a retention offer (a
discount, a message), but only to 200 people. Who should get it?

The project answers in five steps:

1. **Clean** two years of sales records.
2. **Stand on a past date** and describe each customer using only what was known then. That
   date is called the *cutoff*.
3. **Look forward 90 days** from the cutoff to see who bought again. Those who did not are
   called *churned*.
4. **Train a model** that turns the description into a probability of churning.
5. **Turn the probability into money** and choose the 200 customers where an offer is worth
   the most.

The result: choosing by expected profit gives a simulated £1,957 on the test period. Choosing
the 200 most likely to leave loses £1,662. The most important lesson of the project is that
**the customer most likely to leave is often not the one worth saving.**

## 2. The files, in reading order

| # | File | What it does |
|---|---|---|
| 1 | `src/config.py` | All dates, paths and constants. Start here |
| 2 | `run_pipeline.py` | Calls the five steps in order. The table of contents of the project |
| 3 | `src/download.py` | Downloads and unzips the data, only if it is missing |
| 4 | `sql/cleaning.sql` | One table per cleaning step, so each can be counted |
| 5 | `src/clean.py` | Excel to Parquet, runs the SQL, records row counts |
| 6 | `notebooks/01_exploration.ipynb` | Looks at the data and checks the 90-day choice |
| 7 | `sql/features.sql` | Describes each customer at one cutoff |
| 8 | `sql/labels.sql` | Says who churned after that cutoff |
| 9 | `src/features.py` | Runs 7 and 8 for all six cutoffs and joins them |
| 10 | `src/train.py` | Fits the models, chooses one, checks calibration |
| 11 | `src/targeting.py` | Value, expected profit and the five ways of choosing |
| 12 | `src/explain.py` | SHAP contributions for each customer |
| 13 | `src/evaluate.py` | Test results, intervals, business results, app files |
| 14 | `src/plots.py` | The charts |
| 15 | `src/wording.py` | Turns feature values into sentences |
| 16 | `app.py` | The four-page Streamlit app |
| 16b | `src/field.py`, `src/field.html` | The 200 circles: Python picks the people for each rule, a little JavaScript draws them |
| 17 | `tests/test_pipeline.py` | Small hand-made examples that prove the logic |
| 18 | `src/utils.py`, `conftest.py` | Small helpers |

### SQL you will meet

- `WITH name AS (...)` makes a temporary named table, so a long query reads as steps.
- `GROUP BY customer_id` turns many rows per customer into one.
- `LAG(day) OVER (PARTITION BY customer_id ORDER BY day)` fetches the previous purchase day of
  the same customer. Subtracting gives the gap.
- `SUM(x) FILTER (WHERE ...)` adds up only some rows.
- `LEFT JOIN` keeps every customer even when there is nothing to join, for example someone
  with no cancellations.

## 3. The concepts, with examples from this project

### Churn definition

A subscription has a clear cancel button. A shop does not: people just stop. So churn is a
rule we write. Here: bought in the last 180 days, then nothing for 90 days. Change the rule and
every number changes.

### Leakage

**Leakage** is when the model gets information it would not have had at the time of the
prediction. Example: at a cutoff of 10 September, a feature "total spend in 2011" would include
autumn purchases, which reveal that the customer did not leave. The model would look brilliant
and be useless. The test `test_future_rows_do_not_change_features` adds fake purchases after
the cutoff and checks that no feature moves.

### Time-based split

| Use | Cutoffs | Churn rate |
|---|---|---|
| Train | 17 Jun 2010, 15 Sep 2010, 14 Dec 2010, 14 Mar 2011 | 51%, 39%, 65%, 57% |
| Validation (choosing) | 12 Jun 2011 | 50% |
| Test (final score) | 10 Sep 2011 | 38% |

A random split would put September rows in training and June rows in testing, so the model
would learn from the future. Splitting by time copies real life: learn from the past, predict
what comes next.

The same customer appears at several cutoffs. That is intended: each row means "this customer
as known on that date". The 12,239 training rows come from 4,482 customers.

### Logistic regression

It multiplies each input by a **weight**, adds them up, and squeezes the total into a number
between 0 and 1 with the S-shaped *sigmoid* function.

Two preparations matter here:

- **Log transform.** Spend is very skewed. `log(1 + spend)` pulls huge values closer.
- **Scaling.** Each input is shifted and divided so that weights can be compared.

Weights learned (per one standard deviation, in log-odds):

| Feature | Weight | Reading |
|---|---|---|
| Number of order days | -0.54 | More order days, lower estimated risk |
| Total spend | -0.25 | More spend, lower risk |
| Current wait compared with usual gap | +0.18 | Later than usual, higher risk |
| Recent spend trend | +0.17 | Surprising: see below |

The trend weight looks backwards. Several inputs overlap (recent spend, recent orders, trend),
and the model shares the credit between them. A customer whose spend is all recent is also
often a new customer. Do not read single weights as cause and effect.

**Missing values:** a one-order customer has no "usual gap". The gap is left empty, an
`is_single_order` flag records why, and the empty value is filled with the median **of the
training data only**.

### Gradient boosting (LightGBM)

It builds many small decision trees one after another. Each new tree tries to correct the
mistakes of the ones before. *Early stopping* stops adding trees when the validation score
stops improving. The best of ten settings had 7 leaves per tree, learning rate 0.01 and 688
trees, with validation ROC-AUC 0.760. Logistic regression had 0.755.

### ROC-AUC

Take one churner and one non-churner at random. ROC-AUC is the chance that the model gives the
churner the higher score. 0.5 is guessing, 1.0 is perfect. The test value of 0.730 means the
model orders such a pair correctly about 73 times in 100.

### PR-AUC

**Precision:** of those I flagged, how many really churned? **Recall:** of all churners, how
many did I flag? PR-AUC summarises precision across all levels of recall. A random ranking
scores the churn rate, here 0.382, so the model's 0.582 must be read next to that.

### Precision in the top 200, and lift

Of the 200 riskiest customers, 69.0% churned. Overall 38.2% did. **Lift** = 69.0 / 38.2 = 1.80:
the list holds 1.8 times as many churners as a random list. Recall is only 13% because 200
contacts cannot reach 1,064 churners.

### Brier score

The average of (predicted probability - what happened, 0 or 1) squared. Lower is better. It
judges the probability itself, not just the order. Test value: 0.214.

### Calibration

A model is calibrated if, among customers given 60%, about 60% churn. It matters because the
profit formula multiplies by the probability.

On validation the raw model predicted 54.8% on average and 50.3% happened. A small second model
(*Platt scaling*) stretched and shifted the scores, and was kept because it improved the
cross-validated Brier score. *Cross-validated* means: fit the correction on four fifths of the
rows, judge it on the other fifth, five times.

On the test period it predicted 49% and 38% happened. A correction learned in summer does not
know that Christmas is coming.

### SHAP

SHAP splits one prediction into a contribution from each feature. They add up (in log-odds)
from the average prediction to this customer's prediction.

Customer 12590 spent £9,341 on a single day, 121 days before the cutoff. Estimate: 41%.

| Feature | Contribution |
|---|---|
| Total spend £9,341 | -0.58 (lowers) |
| Only 1 order day | +0.46 (raises) |
| All spend is older than 90 days | -0.21 (lowers) |
| No order days in the last 90 | +0.20 (raises) |

SHAP explains **the model**. It does not say why the person stopped, and changing a feature
would not necessarily change their behaviour.

### Expected value

Expected value is each outcome's money times its chance.

`expected profit = P(churn) x save rate x value x margin - contact cost`

Customer 15749: 0.542 x 0.20 x £6,466 x 0.25 - £10 = about **£165**. A typical customer on the
"highest risk" list is worth only £51 per 90 days, so even a certain churner gives
1.0 x 0.20 x £51 x 0.25 - £10 = about **-£7**.

Scoring the list afterwards uses what really happened: a contacted customer who did churn
earns 0.20 x value x 0.25 - £10, and one who did not costs £10.

### Bootstrap interval

To see how much a result depends on which customers happened to be in the test set: draw
2,783 customers *with replacement*, recompute, and repeat 1,000 times. The middle 95% of the
results is the interval. For the profit: £853 to £3,300.

## 4. Why each major choice, and the alternative

| Choice | Alternative | Why not |
|---|---|---|
| Churn = 90 days of silence | 60 or 180 days | 60 flags many normal pauses; 180 leaves too few cutoffs |
| 180 days of history | All history | Later cutoffs would have more history than early ones |
| Several training cutoffs | One | More rows and several seasons |
| Time split | Random split | Leaks the future |
| Logistic regression | LightGBM | Nearly equal, and easier to explain |
| Expected profit ranking | Risk ranking | Risk ignores how much a customer is worth |
| SQL for features | pandas only | SQL is what analysts use, and the queries read as definitions |
| DuckDB | A database server | Nothing to install or run |
| Cap value at the 99th percentile | No cap | A few wholesalers would dominate |

## 5. Twenty interview questions

1. **What problem does this solve?** Choosing which 200 customers get a retention offer, to
   maximise expected profit, not just to predict churn.
2. **How did you define churn?** No purchase in the 90 days from the cutoff, for customers
   active in the previous 180. I checked it against purchase gaps: 81.9% are 90 days or less.
3. **What is wrong with that definition?** Occasional buyers look churned. About 18% of gaps
   are longer than 90 days.
4. **How did you avoid leakage?** Features read only rows before the cutoff, each label window
   ends where the next cutoff begins, imputation is fitted on training data, and a test adds
   future rows to prove nothing changes.
5. **Why not a random split?** The model will be used on the future. A random split lets it
   learn from the future.
6. **Why does one customer appear several times?** Each row is a different date with different
   known history. It is one test row per customer, so the test bootstrap is valid.
7. **Which models did you compare?** A recency rule (0.656 ROC-AUC), logistic regression
   (0.730) and LightGBM (0.730).
8. **Why logistic regression?** On validation LightGBM led by only 0.005, below the 0.01 margin
   I had set in advance.
9. **Why not accuracy?** It depends on a threshold and the churn rate, and says nothing about
   the top of the ranking, which is what a budget of 200 uses.
10. **What is a lift of 1.80?** The top 200 hold 1.8 times as many churners as a random 200.
11. **Is the model calibrated?** Roughly on validation. On test it overstated risk: 49%
    predicted, 38% actual.
12. **Why did it overstate?** The test window is before Christmas, when more people return.
    Churn across cutoffs ranges from 38% to 65%.
13. **How would you fix that?** Add season information and more years of data, or recalibrate
    on the same season of the previous year. I would test any of these on new data.
14. **Why did targeting the riskiest customers lose money?** Their average value was £51, too
    small to cover a £10 contact.
15. **Is £1,957 real money?** No. It is a simulation using an assumed 20% save rate, 25% margin
    and £10 cost.
16. **How would you get the true save rate?** An A/B test: offer to a random half of the
    selected customers and compare how many buy again.
17. **What is better than churn probability for targeting?** *Uplift modelling*: predicting who
    changes behaviour because of the offer. It needs data from a past experiment.
18. **How sensitive is the result?** At a 10% save rate and £10 cost the list loses £22. The
    method still ranks first, but the campaign would not be worth running.
19. **What do the SHAP values tell you?** What moved the model's estimate. Not causes.
20. **What would you do next with more time?** Net cancellations out of customer value, test on
    a second season, and design the A/B test.

## 6. Five changes to try yourself

Commit first, so `git restore .` puts everything back. After each change run
`run_pipeline.py`, then compare `metrics.json`. Treat the test numbers as learning only: if you
keep a change because the test score went up, the test set is no longer a fair test.

1. **Change the churn window.** Set `CHURN_DAYS = 60` in `config.py`. Predict first: will the
   churn rate rise or fall? (The hand-made label test still passes. Why?)
2. **Remove the simplicity rule.** Set `SIMPLICITY_MARGIN = 0.0`. Which model is chosen, and
   what happens to the profit?
3. **Add a feature.** In `features.sql` add the largest single-day spend (`MAX(spend)` in
   `order_stats`). Add its name to `FEATURES` in `features.py`, to `LOG_FEATURES` in
   `train.py`, and to `LABELS` and `describe` in `wording.py`. Compare validation ROC-AUC.
4. **Change the assumptions.** In the app, find a contact cost at which the expected-profit
   list stops making money. Check your answer against the formula.
5. **Subtract cancellations from value.** In `evaluate.py`, multiply `total_spend` by
   `(1 - cancelled_share).clip(0, 1)` before calling `customer_value`. Which customers leave the
   top 200?
