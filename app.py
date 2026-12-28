"""Streamlit app. It only reads app_data/; it never downloads or trains anything.

Run with: streamlit run app.py
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (APP_DATA_DIR, BUDGET, CONTACT_COST, MARGIN, SAVE_RATE, TEST_CUTOFF)
from src.targeting import METHODS, customer_value, method_profits, profit_curves, rank
from src.wording import LABELS, describe

ACCENT, GREY, DARK, AMBER = "#0F766E", "#A8A29E", "#44403C", "#B45309"
MODEL_NAMES = {
    "simple_rule": "Simple rule (days since last purchase)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
}

st.set_page_config(page_title="Which 200 customers?", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 4rem;}
h1 {font-size: 2rem !important; letter-spacing: -0.02em;}
h2, h3 {letter-spacing: -0.01em;}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.75rem; margin: 0.5rem 0 1.25rem;}
.card {background: #fff; border: 1px solid #E7E5E4; border-top: 3px solid #0F766E;
       border-radius: 8px; padding: 0.8rem 1rem;}
.card .value {font-size: 1.6rem; font-weight: 700; line-height: 1.2;}
.card .label {font-size: 0.82rem; color: #57534E;}
.result {border-left: 4px solid #0F766E; padding: 0.4rem 0 0.4rem 1rem; font-size: 1.15rem;
         margin: 0.5rem 0 1rem;}
.footer {border-top: 1px solid #E7E5E4; margin-top: 2.5rem; padding-top: 0.8rem;
         font-size: 0.78rem; color: #78716C;}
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
        plot_bgcolor="#FFFFFF", font=dict(color="#1C1917", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=x_title, gridcolor="#EEECEB", automargin=True, fixedrange=True),
        yaxis=dict(title=y_title, gridcolor="#EEECEB", automargin=True, fixedrange=True),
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
    figure.update_xaxes(range=[low - 0.35 * span, high + 0.3 * span])
    show(figure, "Simulated profit (£)", "", 290)


def footer() -> None:
    st.markdown(
        '<div class="footer">Data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine '
        'Learning Repository. <a href="https://doi.org/10.24432/C5CG6D">'
        'doi.org/10.24432/C5CG6D</a>. Licensed under CC BY 4.0. A portfolio project, not work '
        'done for the retailer. All profit figures are simulated.</div>',
        unsafe_allow_html=True)


# ---- pages -----------------------------------------------------------------

def overview() -> None:
    st.title("Which 200 customers should the store contact?")
    st.write(
        "An online gift store can afford to send a retention offer to only "
        f"{BUDGET} customers. This project predicts who is likely to stop buying, then picks "
        "the 200 where an offer is worth the most.")

    profits = business["simulated_profit"]
    other = business["best_method_excluding_expected_profit"]
    st.markdown(
        f'<div class="result">Picking by expected profit earns a simulated '
        f'<b>{money(profits["expected_profit"])}</b> from {BUDGET} contacts. The next best '
        f'method, {METHODS[other].lower()}, earns {money(profits[other])}.</div>',
        unsafe_allow_html=True)

    scores = test["models"][chosen]
    cards([
        (f"{test['customers']:,}", f"customers scored on {TEST_CUTOFF:%d %b %Y}"),
        (f"{test['churn_rate']:.0%}", "of them made no purchase in the next 90 days"),
        (f"{scores['roc_auc']:.2f}", "ROC-AUC on the test period (0.5 is guessing)"),
        (f"{scores['lift_at_200']:.1f}x", "as many churners in the 200 riskiest as at random"),
    ])

    st.subheader("Five ways to choose the 200")
    profit_bars(profits)
    st.info(
        f"Assumptions, not facts from the data: £{CONTACT_COST:.0f} per contact, "
        f"{SAVE_RATE:.0%} of would-be churners saved, {MARGIN:.0%} margin. The data holds no "
        "record of any past campaign, so the profit is a simulation.")
    st.markdown(
        "**Churn here means** no purchase in the 90 days after the scoring date, for "
        "customers who had bought at least once in the 180 days before it.")
    footer()


def who_to_contact() -> None:
    st.title("Who to contact")
    st.write("Change the assumptions and the list updates. None of these four numbers comes "
             "from the data.")
    left, right = st.columns(2)
    budget = left.slider("Customers to contact", 10, 1000, BUDGET, 10)
    contact_cost = right.slider("Cost per contact (£)", 0.0, 50.0, CONTACT_COST, 0.5)
    save_rate = left.slider("Save rate: would-be churners the offer keeps (%)", 1, 60,
                            round(SAVE_RATE * 100)) / 100
    margin = right.slider("Profit margin (%)", 5, 70, round(MARGIN * 100)) / 100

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
    profit_bars(method_profits(customers, budget, contact_cost, save_rate, margin, draws=500))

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
    footer()


def customer_view() -> None:
    st.title("Customer view")
    ranked = rank(customers, "expected_profit").reset_index(drop=True)
    ids = ranked["customer_id"].astype(int).tolist()
    customer_id = st.selectbox("Customer ID (listed by expected profit, best first)", ids)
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
    figure = go.Figure(go.Bar(
        x=own["day"], y=own["spend"], marker_color=ACCENT, width=1000 * 60 * 60 * 24 * 5,
        customdata=own["units"],
        hovertemplate="%{x|%d %b %Y}<br>£%{y:,.2f}<br>%{customdata} units<extra></extra>"))
    start = pd.Timestamp(TEST_CUTOFF) - pd.Timedelta(days=180)
    figure.add_vrect(x0=start, x1=pd.Timestamp(TEST_CUTOFF), fillcolor=ACCENT, opacity=0.07,
                     line_width=0)
    show(figure, "Purchase date (shaded: last 180 days)", "Spend (£)", 300)

    st.subheader("Main reasons for this risk estimate")
    contributions = explanations.loc[customer_id]
    for feature in contributions.abs().sort_values(ascending=False).head(5).index:
        direction = "raises" if contributions[feature] > 0 else "lowers"
        st.markdown(f"- {describe(feature, row[feature])} — **{direction}** the estimate")
    st.caption(
        "These show how the model reached its number. They are not the reason a person "
        "stopped buying, and changing one of them would not necessarily change what the "
        "customer does. Related measures share credit, so a single line can look surprising.")

    with st.expander("What actually happened in the next 90 days"):
        st.write("No purchase: this customer churned." if row["churned"]
                 else "This customer bought again.")
    footer()


def how_good() -> None:
    st.title("How good is it?")
    st.write(
        f"Tested once on {test['customers']:,} customers at {TEST_CUTOFF:%d %B %Y}, a date no "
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
    footer()


st.navigation([
    st.Page(overview, title="Overview", default=True),
    st.Page(who_to_contact, title="Who to contact", url_path="who-to-contact"),
    st.Page(customer_view, title="Customer view", url_path="customer-view"),
    st.Page(how_good, title="How good is it", url_path="how-good-is-it"),
], position="top").run()
