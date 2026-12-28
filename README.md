# Which 200 customers should an online store try to keep?

Predicts which customers of an online gift store will stop buying, then picks the 200 where a
retention offer is worth the most. SQL features, two models and a simple rule, a time-based
evaluation and a Streamlit app.

**Main result:** choosing 200 customers by expected profit gives a **simulated** £1,957 on the
test period (95% interval £853 to £3,300). The next best method, highest spend, gives £580.
Contacting the 200 most likely to churn **loses** £1,662, because most of them are worth
very little.

**Live app:** https://customer-churn-200.streamlit.app

On the first page, spend 200 offers with any of five rules, then see what really happened. Each
circle is one person, sized by what they spend.

![App overview](reports/figures/app_overview.png)

This is a portfolio project on a public dataset. It was not done for the retailer, no campaign
was run and no money was saved.

## The question

The store can afford to contact 200 customers. Which 200, and what is that worth?

The data has no "churned" column, so churn had to be defined:

- **Who is scored:** customers who bought at least once in the 180 days before the scoring date.
- **Churned:** no purchase in the 90 days starting on that date.

About four in five gaps between a customer's purchase days are 90 days or shorter (81.9%,
median 31 days), so a 90-day silence is unusual. It is not proof that someone has left.

## Method

```mermaid
flowchart LR
    A[Excel file<br/>1,067,371 rows] --> B[Cleaning<br/>DuckDB SQL]
    B --> C[Features and labels<br/>at 6 cutoff dates]
    C --> D[Train: 4 cutoffs<br/>Choose: 1 cutoff]
    D --> E[Test: last cutoff]
    E --> F[Expected profit<br/>pick 200]
    F --> G[Streamlit app]
```

- Features use only data dated before the cutoff. Each label window ends where the next cutoff
  begins. There is no random split.
- Compared: ranking by days since last purchase, logistic regression, and LightGBM.
- Logistic regression was chosen on validation data: LightGBM was ahead by only 0.005 ROC-AUC,
  and the simpler model is easier to explain.
- Expected profit = P(churn) x save rate x value x margin - contact cost.

## Results

Test cutoff 10 September 2011: 2,783 customers, churn rate 38.2%.

| Model | ROC-AUC | PR-AUC (churn rate 0.382) | Brier | Precision in top 200 | Recall in top 200 | Lift |
|---|---|---|---|---|---|---|
| Days since last purchase | 0.656 | 0.528 | n/a | 60.5% | 11.4% | 1.58 |
| **Logistic regression (chosen)** | **0.730** | **0.582** | **0.214** | **69.0%** | **13.0%** | **1.80** |
| LightGBM | 0.730 | 0.583 | 0.224 | 65.5% | 12.3% | 1.71 |

95% bootstrap intervals for the chosen model: ROC-AUC 0.711 to 0.749, PR-AUC 0.551 to 0.615,
Brier 0.207 to 0.221, precision 62.0% to 75.5%, lift 1.63 to 1.96.

### Five ways to choose 200 customers

| Method | Churners among the 200 | Average value per customer | Simulated profit (95% interval) |
|---|---|---|---|
| Random | - | - | -£955 (-£1,064 to -£832) |
| Longest since last purchase | 121 | £173 | -£1,023 (-£1,211 to -£814) |
| Highest spend | 20 | £3,009 | £580 (-£629 to £1,971) |
| Highest churn probability | 138 | £51 | -£1,662 (-£1,712 to -£1,606) |
| **Highest expected profit** | 70 | £1,328 | **£1,957 (£853 to £3,300)** |

Expected profit beats highest spend by £1,377 (95% interval £535 to £2,169).

![Simulated profit by method](reports/figures/profit_by_method.png)

**Assumptions, not facts from the data:** £10 per contact, 20% save rate, 25% margin.

### How much the assumptions matter

Simulated profit of the expected-profit list of 200, at a 25% margin:

| Save rate (assumed) | £2 per contact | £5 | £10 | £20 | £40 |
|---|---|---|---|---|---|
| 5% | £589 | -£11 | -£1,011 | -£3,011 | -£7,011 |
| 10% | £1,578 | £978 | -£22 | -£2,022 | -£6,022 |
| 20% | £3,557 | £2,957 | £1,957 | -£43 | -£4,043 |
| 30% | £5,535 | £4,935 | £3,935 | £1,935 | -£2,065 |
| 40% | £7,514 | £6,914 | £5,914 | £3,914 | -£86 |

Expected profit ranked first of the five methods in all 25 combinations. In many of them it
still loses money: it only loses less.

### Calibration and season

![Churn rate by cutoff](reports/figures/churn_by_cutoff.png)

Churn rates run from 38% to 65% depending on the season. The test window is the run-up to
Christmas, when more customers come back. The model predicted 49% churn on average and 38%
happened. The order of customers is still useful, but the probabilities are too high, and so
was the model's own profit forecast (£2,597 forecast, £1,957 simulated).

![Calibration](reports/figures/calibration.png)

## Limitations

- **The profit is a simulation.** The data records no past campaign, so the save rate is
  unknown. A real company would run an A/B test.
- One save rate is applied to everyone. In reality offers change some customers' minds and not
  others.
- There is only one test period.
- Customer value is past gross spend, capped at £6,466 per 90 days. Later cancellations are
  not subtracted: 1 of the 200 selected has cancellations worth more than half of its spend.
- Rows without a customer ID are dropped. They are 15.2% of sales revenue.
- Many customers are wholesalers, so a few of them drive much of the result.
- The explanations describe the model. They do not show why anyone stopped buying.

## How to run it on Windows

Needs Python 3.11. In PowerShell, from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

To open the app (the files it needs are already in the repo):

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

To rebuild everything, including the 44 MB download:

```powershell
.\.venv\Scripts\python run_pipeline.py
```

To run the tests:

```powershell
.\.venv\Scripts\python -m pytest
```

## Where things are

| Path | What it holds |
|---|---|
| `sql/` | Cleaning, features and labels |
| `src/` | Download, cleaning, training, evaluation, targeting |
| `app.py` | Streamlit app |
| `src/field.py`, `src/field.html` | The interactive circles on the first page |
| `notebooks/01_exploration.ipynb` | Data exploration and the 90-day check |
| `reports/metrics.json` | Every number quoted in the docs |
| `docs/STUDY_GUIDE.md` | The whole project explained from the basics |
| `docs/DECISIONS.md` | Choices made and why |

## Data and licence

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
files in `app_data/` are derived from it (cleaned and summarised) and carry the same credit.
