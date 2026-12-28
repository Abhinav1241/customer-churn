"""Streamlit app. It only reads app_data/; it never downloads or trains anything.

Run with: streamlit run app.py
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (APP_DATA_DIR, BUDGET, CONTACT_COST, MARGIN, SAVE_RATE, TEST_CUTOFF)
from src.field import field_html
from src.targeting import METHODS, customer_value, method_profits, profit_curves, rank
from src.wording import LABELS, describe

ACCENT, GREY, DARK, AMBER = "#0B6B62", "#A39C90", "#44403C", "#9A4D08"
REPO = "https://github.com/Abhinav1241/customer-churn"
MODEL_NAMES = {
    "simple_rule": "Simple rule (days since last purchase)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
}

st.set_page_config(page_title="Which 200 customers?", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 4rem;}
h1 {font-size: clamp(1.9rem, 5vw, 2.7rem) !important; line-height: 1.12 !important;
    letter-spacing: -0.015em; font-weight: 600 !important;}
h2, h3 {letter-spacing: -0.005em; font-weight: 600 !important; margin-top: 1rem;}
.lead {font-size: 1.12rem; color: #44403C; max-width: 40rem;}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.6rem; margin: 0.5rem 0 1.25rem;}
.card {background: #fff; border: 1px solid #DED8CD; border-radius: 10px; padding: 0.75rem 0.9rem;}
.card .value {font: 600 1.65rem/1.2 "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
              font-variant-numeric: tabular-nums;}
.card .label {font-size: 0.82rem; color: #5C574F;}
.result {border-left: 4px solid #0B6B62; padding: 0.2rem 0 0.2rem 1rem; font-size: 1.15rem;
         margin: 0.5rem 0 1.4rem;}
.footer {border-top: 1px solid #DED8CD; margin-top: 2rem; padding-top: 0.8rem;
         font-size: 0.82rem; color: #5C574F;}
.stButton button, .stDownloadButton button {min-height: 44px;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #5C574F !important;
                                                                  opacity: 1 !important;}
[data-testid="stPageLink"] a {min-height: 44px; border: 1px solid #DED8CD; border-radius: 10px;
                              background: #fff; padding: 0.4rem 0.9rem;}
a:focus-visible, button:focus-visible {outline: 3px solid #0B6B62 !important; outline-offset: 2px;}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {animation: none !important; transition: none !important;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    customers = pd.read_parquet(APP_DATA_DIR / "customers.parquet")
    explanations = pd.read_parquet(APP_DATA_DIR / "explanations.parquet")
    history = pd.read_parquet(APP_DATA_DIR / "history.parquet")
    metrics = json.loads((APP_DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
    return customers, explanations.set_index("customer_id"), history, metrics


customers, explanations, history, metrics = load()
test = metrics["test"]
business = metrics["business"]
chosen = metrics["validation"]["chosen_model"]


# ---- small building blocks -------------------------------------------------

def money(amount: float) -> str:
    return f"-£{abs(amount):,.0f}" if amount < 0 else f"£{amount:,.0f}"


def cards(items: list) -> None:
    html = "".join(f'<div class="card"><div class="value">{value}</div>'
                   f'<div class="label">{label}</div></div>' for value, label in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def show(figure: go.Figure, x_title: str, y_title: str, height: int = 340) -> None:
    figure.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#1C1917", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=x_title, gridcolor="#E4DED3", automargin=True, fixedrange=True),
        yaxis=dict(title=y_title, gridcolor="#E4DED3", automargin=True, fixedrange=True),
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def profit_bars(profits: dict) -> None:
    order = sorted(profits, key=profits.get)
    best = order[-1]
    figure = go.Figure(go.Bar(
        x=[profits[m] for m in order], y=[METHODS[m] for m in order], orientation="h",
        marker_color=[ACCENT if m == best else GREY for m in order],
        text=[money(profits[m]) for m in order], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: £%{x:,.0f}<extra></extra>"))
    # leave room for the value labels at both ends, also on a phone
    low, high = min(0, *profits.values()), max(0, *profits.values())
    span = high - low
    figure.update_xaxes(range=[low - 0.5 * span, high + 0.45 * span])
    show(figure, "Simulated profit (£)", "", 290)


def data_table(label: str, table: pd.DataFrame) -> None:
    """The plain version of a chart, for screen readers and anyone who prefers numbers."""
    with st.expander(label):
        st.dataframe(table, hide_index=True, width="stretch")


def next_step(page: str, label: str) -> None:
    """One obvious way onward at the end of each page."""
    st.page_link(PAGES[page], label=f"Next: {label}  →")


def footer() -> None:
    st.markdown(
        '<div class="footer">Data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine '
        'Learning Repository. <a href="https://doi.org/10.24432/C5CG6D">'
        'doi.org/10.24432/C5CG6D</a>. Licensed under CC BY 4.0. A portfolio project, not work '
        'done for the retailer. All profit figures are simulated.<br>Project by Abhinav Awasthi. '
        f'<a href="{REPO}">Code on GitHub</a> · '
        '<a href="https://github.com/Abhinav1241">Get in touch through GitHub</a></div>',
        unsafe_allow_html=True)


# ---- pages -----------------------------------------------------------------

def overview() -> None:
    st.title("A store can contact 200 customers. Which 200?")
    profits = business["simulated_profit"]
    st.markdown(
        '<p class="lead">The obvious answer is the people most likely to leave. In this data '
        f'that loses a simulated <b>{money(-profits["highest_risk"])}</b>. Weighing risk against '
        f'what each customer spends earns <b>{money(profits["expected_profit"])}</b>. '
        'Try it yourself.</p>', unsafe_allow_html=True)

    st.iframe(field_html(customers), height="content")

    low, high = business["simulated_profit_intervals_95"]["expected_profit"]
    data_table("The same results as a table", pd.DataFrame([
        {"Rule": METHODS[m],
         "Churners among the 200": str(business["selection"].get(m, {}).get(
             "churners_contacted", f"about {BUDGET * test['churn_rate']:.0f}")),
         "Simulated profit": money(v)}
        for m, v in sorted(profits.items(), key=lambda item: -item[1])]))
    st.caption(
        f"None of the cost, save rate or margin comes from the data: no past campaign is "
        f"recorded. The 95% interval for the best rule is {money(low)} to {money(high)}.")

    st.subheader("Why the obvious answer fails")
    risk = business["selection"]["highest_risk"]
    best = business["selection"]["expected_profit"]
    cards([
        (money(risk["average_value_pounds"]),
         f"average 90-day spend of the riskiest 200. An offer costs £{CONTACT_COST:.0f}"),
        (money(best["average_value_pounds"]), "average for the expected-profit 200"),
        (f"{test['models'][chosen]['roc_auc']:.2f}", "ROC-AUC of the model (0.5 is guessing)"),
    ])
    st.markdown(
        "**Churn here means** no purchase in the 90 days after the scoring date "
        f"({TEST_CUTOFF:%d %B %Y}), for customers who had bought at least once in the 180 days "
        "before it.")
    next_step("who", "change the assumptions")
    footer()


def who_to_contact() -> None:
    st.title("Who to contact")
    st.write("Change the assumptions and the list updates. None of these four numbers comes "
             "from the data.")
    defaults = {"budget": BUDGET, "cost": CONTACT_COST, "save": round(SAVE_RATE * 100),
                "margin": round(MARGIN * 100)}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    left, right = st.columns(2)
    budget = left.slider("Customers to contact", 10, 1000, step=10, key="budget")
    contact_cost = right.slider("Cost per contact (£)", 0.0, 50.0, step=0.5, key="cost")
    save_rate = left.slider("Save rate: would-be churners the offer keeps (%)", 1, 60,
                            key="save") / 100
    margin = right.slider("Profit margin (%)", 5, 70, key="margin") / 100
    st.button("Reset to the starting assumptions",
              on_click=lambda: st.session_state.update(defaults))

    ranked = rank(customers, "expected_profit", save_rate, margin, contact_cost)
    top = ranked.head(budget)
    losing = int((top["expected_profit"] < 0).sum())
    cards([
        (money(top["expected_profit"].sum()), "profit the model expects from this list"),
        (f"{int((ranked['expected_profit'] > 0).sum()):,}",
         "customers worth contacting (expected profit above zero)"),
        (f"{top['probability'].mean():.0%}", "average predicted churn risk on the list"),
    ])
    if losing:
        st.warning(f"{losing:,} of these {budget:,} contacts are expected to lose money. "
                   "Under these assumptions a smaller list would do better.")

    table = pd.DataFrame({
        "Rank": np.arange(1, len(top) + 1),
        "Customer ID": top["customer_id"].astype(int).astype(str),
        "Churn risk (%)": (top["probability"] * 100).round(0),
        "Value per 90 days (£)": top["value"].round(0),
        "Expected profit (£)": top["expected_profit"].round(2),
        "Days since last purchase": top["recency_days"].astype(int),
    })
    st.dataframe(table, hide_index=True, width="stretch", height=390)
    st.download_button("Download this list (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="customers_to_contact.csv", mime="text/csv")

    st.subheader(f"Which way of choosing {budget:,} customers earns most?")
    st.caption("Scored with what really happened in the 90 days after the scoring date. A "
               "live campaign could not know this in advance.")
    profit_bars(method_profits(customers, budget, contact_cost, save_rate, margin))

    st.subheader("Profit as the list grows")
    curves = profit_curves(customers, contact_cost, save_rate, margin)
    figure = go.Figure()
    styles = {"random": (GREY, "dot"), "longest_since_purchase": (GREY, "solid"),
              "highest_spend": (DARK, "solid"), "highest_risk": (AMBER, "solid"),
              "expected_profit": (ACCENT, "solid")}
    for method, (colour, dash) in styles.items():
        figure.add_trace(go.Scatter(
            x=curves["contacted"], y=curves[method], name=METHODS[method],
            line=dict(color=colour, dash=dash, width=3 if method == "expected_profit" else 1.5)))
    figure.add_vline(x=budget, line_dash="dash", line_color="#1C1917", line_width=1)
    show(figure, "Customers contacted", "Simulated profit (£)", 420)
    steps = [n for n in (50, 100, 200, 400, 800, len(curves)) if n <= len(curves)]
    data_table("Profit at a few list sizes, as a table", pd.DataFrame(
        [{"Customers contacted": n,
          **{METHODS[m]: money(curves[m].iloc[n - 1]) for m in styles}} for n in steps]))
    next_step("customer", "look at one customer")
    footer()


def customer_view() -> None:
    st.title("Customer view")
    ranked = rank(customers, "expected_profit").reset_index(drop=True)
    ids = ranked["customer_id"].astype(int).tolist()
    st.session_state.setdefault("customer", ids[0])

    def move(step: int) -> None:
        at = ids.index(st.session_state["customer"])
        st.session_state["customer"] = ids[(at + step) % len(ids)]

    customer_id = st.selectbox("Customer ID (listed by expected profit, best first)", ids,
                               key="customer")
    previous, following = st.columns(2)
    previous.button("← Higher ranked", on_click=move, args=(-1,), width="stretch")
    following.button("Lower ranked →", on_click=move, args=(1,), width="stretch")
    position = ids.index(customer_id)
    row = ranked.iloc[position]

    cards([
        (f"{row['probability']:.0%}", "predicted churn risk"),
        (money(row["value"]), "value: average spend per 90 days"),
        (money(row["expected_profit"]), "expected profit of contacting"),
        (f"{position + 1:,} of {len(ids):,}", "rank by expected profit"),
    ])

    st.subheader("Purchase history")
    own = history[history["customer_id"] == customer_id]
    start = pd.Timestamp(TEST_CUTOFF) - pd.Timedelta(days=180)
    figure = go.Figure(go.Bar(
        x=own["day"], y=own["spend"],
        # colour what the model sees, grey the rest
        marker_color=[ACCENT if day >= start else GREY for day in own["day"]], width=1000 * 60 * 60 * 24 * 5,
        customdata=own["units"],
        hovertemplate="%{x|%d %b %Y}<br>£%{y:,.2f}<br>%{customdata} units<extra></extra>"))
    figure.add_vrect(x0=start, x1=pd.Timestamp(TEST_CUTOFF), fillcolor=ACCENT, opacity=0.07,
                     line_width=0)
    show(figure, "Purchase date (shaded: last 180 days)", "Spend (£)", 300)
    data_table("Purchases as a table", pd.DataFrame({
        "Date": own["day"].dt.strftime("%d %b %Y"), "Spend (£)": own["spend"].round(2),
        "Units": own["units"]}))

    st.subheader("Main reasons for this risk estimate")
    contributions = explanations.loc[customer_id]
    for feature in contributions.abs().sort_values(ascending=False).head(5).index:
        direction = "▲ raises" if contributions[feature] > 0 else "▼ lowers"
        st.markdown(f"- {describe(feature, row[feature])}: **{direction}** the estimate")
    st.caption(
        "These show how the model reached its number. They are not the reason a person "
        "stopped buying, and changing one of them would not necessarily change what the "
        "customer does. Related measures share credit, so a single line can look surprising.")

    with st.expander("What actually happened in the next 90 days"):
        st.write("No purchase: this customer churned." if row["churned"]
                 else "This customer bought again.")
    next_step("quality", "how far to trust this")
    footer()


def how_good() -> None:
    st.title("How good is it?")
    st.write(
        f"Tested on {test['customers']:,} customers at {TEST_CUTOFF:%d %B %Y}, a date no "
        f"model was fitted or chosen on. {test['churn_rate']:.0%} of them churned.")

    rows = []
    for name, scores in test["models"].items():
        low, high = test["intervals_95"][name]["roc_auc"]
        rows.append({
            "Model": MODEL_NAMES[name] + (" (chosen)" if name == chosen else ""),
            "ROC-AUC": f"{scores['roc_auc']:.3f}",
            "95% interval": f"{low:.3f} to {high:.3f}",
            "PR-AUC": f"{scores['pr_auc']:.3f}",
            "Churn rate": f"{test['churn_rate']:.3f}",
            "Brier": "n/a" if scores["brier"] is None else f"{scores['brier']:.3f}",
            "Precision in top 200": f"{scores['precision_at_200']:.0%}",
            "Recall in top 200": f"{scores['recall_at_200']:.0%}",
            "Lift": f"{scores['lift_at_200']:.2f}x",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("On a narrow screen, swipe the table sideways to see every measure.")
    st.caption("ROC-AUC and PR-AUC: higher is better. A random ranking scores 0.5 on ROC-AUC "
               "and the churn rate on PR-AUC. Brier: lower is better.")

    st.subheader("Calibration: do the probabilities mean what they say?")
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect", mode="lines",
                                  line=dict(color=GREY, dash="dot")))
    for name, colour in [("validation", DARK), ("test", ACCENT)]:
        points = test["calibration"][name]
        figure.add_trace(go.Scatter(
            x=[p["predicted"] for p in points], y=[p["actual"] for p in points],
            name=name.title(), mode="lines+markers", line=dict(color=colour)))
    show(figure, "Predicted churn probability", "Share that actually churned", 380)
    data_table("Calibration as a table (test period, ten equal groups)", pd.DataFrame([
        {"Predicted": f"{p['predicted']:.0%}", "Actually churned": f"{p['actual']:.0%}",
         "Customers": p["customers"]} for p in test["calibration"]["test"]]))
    st.write(
        f"On the test period the model predicted {test['mean_predicted_probability']:.0%} "
        f"churn on average and {test['churn_rate']:.0%} happened. It overstates risk in the "
        "run-up to Christmas, when more customers than usual come back.")

    st.subheader("Lift: churners found as the list grows")
    actual = customers["churned"].to_numpy()
    share = np.arange(1, len(actual) + 1) / len(actual) * 100
    figure = go.Figure(go.Scatter(x=[0, 100], y=[0, 100], name="Random",
                                  line=dict(color=GREY, dash="dot")))
    for name, score, colour in [("Days since last purchase", customers["recency_days"], DARK),
                                (MODEL_NAMES[chosen], customers["probability"], ACCENT)]:
        order = np.argsort(-score.to_numpy(), kind="stable")
        found = np.cumsum(actual[order]) / actual.sum() * 100
        figure.add_trace(go.Scatter(x=share, y=found, name=name, line=dict(color=colour)))
    show(figure, "Customers contacted, highest score first (%)", "Churners found (%)", 380)

    st.subheader("What the model relies on")
    importance = metrics["feature_importance"]
    top = list(importance)[:8][::-1]
    show(go.Figure(go.Bar(x=[importance[f] for f in top], y=[LABELS[f] for f in top],
                          orientation="h", marker_color=ACCENT)),
         "Average SHAP size (log-odds)", "", 340)

    low, high = business["simulated_profit_intervals_95"]["expected_profit"]
    st.subheader("Limitations")
    st.markdown(f"""
- **The profit is simulated.** No past campaign is recorded, so the save rate is unknown. A
  real company would run an A/B test before trusting any of these pounds.
- **One save rate for everyone** is unrealistic. Some customers respond to offers, others would
  have stayed or left regardless.
- **The estimate is uncertain.** The 95% interval for the simulated profit at the default
  settings runs from {money(low)} to {money(high)}.
- **One test period**, just before Christmas. Other seasons may behave differently.
- **Churn is our definition.** Someone who buys once a year is counted as churned.
- **Customers without an ID** are left out: {metrics['cleaning']['share_of_sales_revenue_anonymous']:.0%}
  of sales revenue.
- **Value is past spend**, capped at {money(metrics['validation']['value_cap_pounds'])} per 90
  days, and does not subtract later cancellations.
""")
    next_step("made", "how this was made")
    footer()


def how_made() -> None:
    cleaning = metrics["cleaning"]
    validation = metrics["validation"]
    st.title("How it was made")
    st.markdown('<p class="lead">From a spreadsheet of sales to a decision: the problems that '
                'needed thought, what was chosen and why, and what is still weak.</p>',
                unsafe_allow_html=True)
    cards([
        (f"{cleaning['rows_raw']:,}", "rows in the raw file"),
        (f"{cleaning['rows_purchases']:,}", "purchase rows after cleaning"),
        (f"{cleaning['customers_with_a_purchase']:,}", "customers with a purchase"),
    ])

    st.subheader("The goal")
    st.write("Not to predict churn for its own sake, but to choose who receives a limited "
             "number of offers and to say what that choice might be worth.")

    st.subheader("Problems that needed thought")
    st.markdown(f"""
- **Nothing says who left.** A shop has no cancel button, so churn had to be defined: 90 days
  without a purchase. {metrics['purchase_gaps']['share_within_90_days']:.0%} of the gaps between
  purchase days are 90 days or shorter.
- **The future must not leak in.** Features read only rows before each cutoff date, and a test
  adds fake future purchases to prove nothing changes.
- **Results drifted between runs.** Removing duplicates returned rows in no fixed order, and one
  model is sensitive to order. Sorting the rows made every run identical.
- **Seasons move the answer.** The model predicted {test['mean_predicted_probability']:.0%} churn
  before Christmas and {test['churn_rate']:.0%} happened.
""")

    st.subheader("Decisions, and the alternative")
    st.dataframe(pd.DataFrame([
        ("Logistic regression", "LightGBM",
         f"Ahead by only {validation['lightgbm_minus_logistic_roc_auc']:.3f} on validation"),
        ("Rank by expected profit", "Rank by risk", "Risk ignores what a customer is worth"),
        ("Split by time", "Random split", "A random split learns from the future"),
        ("Each dot drawn by code", "A stock chart", "One picture shows why the rules differ"),
    ], columns=["Chosen", "Instead of", "Why"]), hide_index=True, width="stretch")

    st.subheader("What I would improve")
    st.markdown("""
- Run an A/B test, to replace the assumed save rate with a measured one.
- Test on a second season, not only the run-up to Christmas.
- Subtract cancellations from customer value.
""")
    st.link_button("Read the code and the study guide", REPO)
    next_step("overview", "back to the 200")
    footer()


PAGES = {
    "overview": st.Page(overview, title="Overview", default=True),
    "who": st.Page(who_to_contact, title="Who to contact", url_path="who-to-contact"),
    "customer": st.Page(customer_view, title="Customer view", url_path="customer-view"),
    "quality": st.Page(how_good, title="How good is it", url_path="how-good-is-it"),
    "made": st.Page(how_made, title="How it was made", url_path="how-it-was-made"),
}
st.navigation(list(PAGES.values()), position="top").run()
