# Decisions

Each choice, why it was made, and where it differs from the original brief.

## Data and cleaning

| Choice | Reason |
|---|---|
| Read Excel with `python-calamine`, save to Parquet | Fast, and the slow format is read only once |
| Remove every exact duplicate row | 22,202 copies come from the two sheets overlapping. Another 12,133 are repeats inside one sheet. Some of those could be real repeat scans; the brief asks for exact duplicates to go |
| A product code starts with five digits | Simple and checkable. The excluded codes are listed in `metrics.json`. `PADS` and `SP1002` may be real products, but they are 19 rows |
| Trim text and upper-case stock codes | So that `85123a` and `85123A` are one product |
| Cancellations also need a product code | A refunded postage fee says little about the customer |
| Anonymous revenue is measured on positive sales, including fees | It answers "how much money do the dropped rows carry" |

## Churn definition and features

| Choice | Reason |
|---|---|
| Keep the 90-day window | 81.9% of gaps between purchase days are 90 days or shorter. Limits are discussed in the notebook |
| An "order" is a day with a purchase, not an invoice | Two invoices on one day are one shopping occasion, and would otherwise create gaps of zero days |
| Spend is gross; cancellations are separate features | Follows the brief. A cancelled order still counts in spend, which is a known weakness |
| Spend trend = (recent - earlier) / (recent + earlier) | Bounded from -1 to +1, so one huge customer cannot distort it |
| `is_uk` comes from the latest purchase | A few customers have more than one country |
| The notebook and gap statistics use only data before the test cutoff | The test period should not shape any decision |

## Models

| Choice | Reason |
|---|---|
| Keep logistic regression unless LightGBM wins by more than 0.01 validation ROC-AUC | Rule written into `config.py` before any result was seen. The gap was 0.005 |
| Ten written-out LightGBM settings, early stopping on validation | A small search, as asked. Early stopping on validation slightly favours LightGBM, which makes choosing logistic regression safer |
| Calibrate only if 5-fold cross-validated Brier on validation improves by more than 0.002 | It improved from 0.2016 to 0.1993, so a sigmoid (Platt) calibrator was fitted on all of validation |
| No refit on train plus validation before testing | The calibrator was fitted to the model trained on the training cutoffs |
| No Brier score for the simple rule | "Days since last purchase" is not a probability |
| SHAP installed, so no permutation importance fallback | For logistic regression the linear explainer is used |

## Business decision

| Choice | Reason |
|---|---|
| Value = 180-day spend / 2, capped at the training 99th percentile | As the brief defines it |
| Random = average of 2,000 draws; its bootstrap and sensitivity figures use the exact average | Same quantity, no sampling noise, quicker |
| Added 95% intervals for simulated profit | A profit figure from one test period looks more certain than it is |
| Gross-spend weakness reported, value not changed | Changing the value definition after seeing test results would be tuning |

## Test set

Model choice, features and settings were fixed using training and validation data. The pipeline
was then run on the test set, and run again several times afterwards to fix repeatability, add
fields to `metrics.json` and fix chart labels. No modelling choice was changed after test
results were seen.

One thing did change between runs: the first run did not reproduce exactly, because DuckDB
returned deduplicated rows in no fixed order. LightGBM is sensitive to row order. Sorting the
rows and using one thread fixed it. LightGBM's figures moved slightly; the chosen model's ranking
metrics and the profit figures did not.

## Website redesign

Made after reading a website creation handbook supplied by the owner.

| Choice | Reason |
|---|---|
| One centrepiece: every customer as a dot | One idea and one main visual event. It shows why the rules differ, which bars cannot |
| Canvas and about 250 lines of HTML, CSS and JavaScript, no 3D library | The simplest technique that works |
| Two steps: pick a rule, then reveal | The visitor controls the pace, and the discovery means something |
| Solid dot and ring, not only two colours | Colour is never the only signal |
| Nothing moves by itself; motion is off with reduced motion | No pause control needed, and no motion sickness |
| Arrow keys, labels on the dots, a table under every chart | A canvas is invisible to screen readers |
| A "How it was made" page | Show decisions and problems, not only the result |
| No "my role" section | Only the owner can say what their role was |

## Second visual redesign

The first redesign kept the old layout. This one replaces it; the data and model are unchanged.
Before choosing type and colour, the common signs of a machine-made page were checked
([Anthropic's frontend design skill](https://github.com/anthropics/skills/tree/main/skills/frontend-design),
[a study of 1,100 pages](https://daily.dev/blog/how-to-make-website-not-look-ai-generated/),
[Datawrapper on colour blindness](https://www.datawrapper.de/blog/colorblindness-part2)).

| Choice | Reason |
|---|---|
| Wide layout with one console on the first page | Choice, dots and result are on one laptop screen |
| "Airmail": blue and red on cool white, a striped envelope edge | Taken from the subject, offers posted to customers |
| Blue for what a rule gets right, red for money wasted, plus solid and ring | Blue and red stay apart for red-green colour blindness; shape carries it too |
| Archivo (narrow and heavy for headlines) and Source Sans 3 for text | A catalogue-like headline over a quiet, readable text face. Atkinson Hyperlegible was tried and dropped: its slashed zeros made figures look like code |
| Palette built in OKLCH, contrast checked | Text colours are all at least 4.5:1 |
| Removed: dark theme, monospace labels, numbered menu, rows of big numbers, arrows on links | All are common signs of a default, unconsidered design |
| Squares and bars drawn to scale | The difference in size is the argument |

## Differences from the brief

- The app was later deployed to Streamlit Community Cloud (Python 3.11) at the owner's request:
  https://customer-churn-200.streamlit.app
- Extra files: `src/config.py`, `src/utils.py`, `src/explain.py`, `src/plots.py`,
  `src/wording.py` and `conftest.py`, to keep each file short.
- Commits were made at the end in logical groups, not as each milestone was reached. Their
  timestamps are real, so they sit close together.
- The app screenshot was taken with Playwright from a temporary environment, so it is not a
  project requirement.
- Python 3.11 was used.
