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

INK, ACCENT, GREY, DARK, AMBER = "#121E39", "#194CB1", "#9AA3B5", "#3E475A", "#C83122"
REPO = "https://github.com/Abhinav1241/customer-churn"
MODEL_NAMES = {
    "simple_rule": "Simple rule (days since last purchase)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
}

st.set_page_config(page_title="Which 200 customers?", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1240px; padding: 3rem 1.5rem 3rem;}
/* headlines: one family, narrow and heavy like a catalogue price */
h1 {font-stretch: 72%; font-size: clamp(2.2rem, 4.4vw, 3.2rem) !important; line-height: 1.02 !important;
    font-weight: 850 !important; padding-bottom: .4rem !important;}
h2 {font-stretch: 80%; font-size: clamp(1.6rem, 2.8vw, 2.15rem) !important; font-weight: 800 !important;}
h3 {font-size: 1.15rem !important; font-weight: 700 !important;}
.lead {font-size: 1.1rem; color: #515B6F; max-width: 76rem; margin-bottom: .7rem;}
.lead b {color: #121E39;}
.fig {font-family: Archivo, sans-serif; font-weight: 700; font-variant-numeric: tabular-nums;}

/* menu: every destination visible, the current one underlined */
.st-key-topbar {border-bottom: 2px solid #121E39; gap: 0; flex-wrap: nowrap !important;
                overflow-x: auto;}
.st-key-topbar > div {flex: 0 0 auto !important; width: auto !important;}
.st-key-topbar a {min-height: 44px; padding: .5rem .9rem; border-radius: 0; white-space: nowrap;}
.st-key-here a {background: #121E39 !important;}
.st-key-here a * {color: #FFFFFF !important;}

/* a plain statement with its numbers in it */
.statement {font-size: 1.3rem; line-height: 1.55; margin: 0 0 1.1rem; max-width: 46rem;}
.statement b {font: 800 1.6rem Archivo, sans-serif; font-stretch: 75%; color: #194CB1;}

/* a fact sheet: name on the left, figure on the right */
.facts {width: 100%; margin: .4rem 0 1rem;}
.facts div {display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
            padding: .55rem 0; border-bottom: 1px solid #D4D9E3;}
.facts span {font-size: .92rem; color: #515B6F;}
.facts strong {font: 800 1.5rem Archivo, sans-serif; font-stretch: 78%; white-space: nowrap;}

/* comparison bars, all from zero */
.compare {margin: .5rem 0 1.2rem; max-width: 52rem;}
.compare div {display: grid; grid-template-columns: 15rem minmax(0, 1fr) 4rem; gap: .8rem;
              align-items: center; margin: .45rem 0;}
.compare i {display: block; height: 1.5rem; background: #9AA3B5; width: calc(var(--share) * 100%);}
.compare div.on i {background: #194CB1;}
.compare strong {font: 700 1.15rem Archivo, sans-serif;}

/* areas drawn to scale */
.squares {display: flex; flex-wrap: wrap; align-items: flex-end; gap: 2rem 3.5rem;
          margin: .6rem 0 1.4rem;}
.squares figure {margin: 0; max-width: 15rem;}
.squares i {display: block; margin-bottom: .6rem;}
.squares strong {display: block; font: 800 2.2rem Archivo, sans-serif; font-stretch: 72%;}
.squares figcaption {font-size: .95rem; color: #515B6F;}

/* one hundred stamps for one customer's risk */
.hundred {display: grid; grid-template-columns: repeat(10, 1fr); gap: 3px; max-width: 220px;
          margin: .6rem 0 .8rem;}
.hundred i {aspect-ratio: 1; background: #DDE2EC;}
.hundred i.on {background: #121E39;}

/* reasons: right raises, left lowers */
.reason {display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(90px, 1fr) 4.5rem; gap: .8rem;
         align-items: center; padding: .6rem 0; border-bottom: 1px solid #D4D9E3;}
.reason .axis {position: relative; height: 14px;}
.reason .axis::after {content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px;
                      width: 1px; background: #515B6F;}
.reason .axis i {position: absolute; top: 0; bottom: 0; border: 2px solid #121E39;}
.reason .axis i.up {left: 50%; background: #121E39;}
.reason .axis i.down {right: 50%;}
.reason b {font-size: .92rem;}

/* the story: heading beside its text, like a catalogue entry */
.entry {display: grid; grid-template-columns: 17rem minmax(0, 40rem); gap: 2rem;
        border-top: 1px solid #D4D9E3; padding: 1.2rem 0 .3rem;}
.entry h3 {margin: 0; padding: 0 !important; font-stretch: 85%; font-size: 1.35rem !important;}
.entry p {margin: 0 0 1rem;}
.funnel div {margin: .35rem 0 .8rem;}
.funnel i {display: block; height: 1.4rem; background: #121E39; width: calc(var(--share) * 100%);
           margin-bottom: .25rem;}
.funnel span {font-size: .9rem; color: #515B6F;}

.footer {border-top: 2px solid #121E39; margin-top: 2.5rem; padding-top: .9rem;
         font-size: .85rem; color: #515B6F;}
.stButton button, .stDownloadButton button {min-height: 44px;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #515B6F !important;
                                                                  opacity: 1 !important;}
.st-key-onward a {min-height: 52px; background: #194CB1; border-radius: 4px; padding: .6rem 1.3rem;}
.st-key-onward a * {color: #FFFFFF !important;}
a:focus-visible, button:focus-visible {outline: 3px solid #194CB1 !important; outline-offset: 2px;}
@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem;}
  .st-key-topbar {flex-wrap: wrap !important;}
  .st-key-topbar a {padding: .4rem .55rem;}
  .compare div {grid-template-columns: minmax(0, 1fr) 4rem; gap: .2rem .8rem;}
  .compare span {grid-column: 1 / -1;}
  .reason {grid-template-columns: minmax(0, 1fr) 90px 4.5rem;}
  .reason span:first-child {grid-column: 1 / -1;}
  .entry {grid-template-columns: minmax(0, 1fr); gap: .5rem;}
}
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


def facts(items: list) -> None:
    html = "".join(f"<div><span>{label}</span><strong>{value}</strong></div>"
                   for value, label in items)
    st.markdown(f'<div class="facts">{html}</div>', unsafe_allow_html=True)


def show(figure: go.Figure, x_title: str, y_title: str, height: int = 340) -> None:
    figure.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13, family="Source Sans 3, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=x_title, gridcolor="#DDE2EC", zerolinecolor="#9AA3B5", automargin=True, fixedrange=True),
        yaxis=dict(title=y_title, gridcolor="#DDE2EC", zerolinecolor="#9AA3B5", automargin=True, fixedrange=True),
    )
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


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
    with st.container(key="onward"):
        st.page_link(PAGES[page], label=f"Next: {label}", width="content")


def footer() -> None:
    st.markdown(
        '<div class="footer">Data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine '
        'Learning Repository. <a href="https://doi.org/10.24432/C5CG6D">'
        'doi.org/10.24432/C5CG6D</a>. Licensed under CC BY 4.0. A portfolio project, not work '
        'done for the retailer. All profit figures are simulated.<br>Project by Abhinav Awasthi. '
        f'<a href="{REPO}">Code on GitHub</a>. '
        '<a href="https://github.com/Abhinav1241">Get in touch through GitHub</a>.</div>',
        unsafe_allow_html=True)


# ---- pages -----------------------------------------------------------------

def overview() -> None:
    st.title("A store can contact 200 customers. Which 200?")
    profits = business["simulated_profit"]
    st.markdown(
        '<p class="lead">The obvious answer is the people most likely to leave. In this data '
        f'that loses a simulated <b>{money(-profits["highest_risk"])}</b>. Weighing risk against '
        f'what each customer spends earns <b>{money(profits["expected_profit"])}</b>.</p>',
        unsafe_allow_html=True)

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

    st.header("Why the obvious answer fails")
    risk = business["selection"]["highest_risk"]["average_value_pounds"]
    best = business["selection"]["expected_profit"]["average_value_pounds"]

    def square(amount: float, colour: str, text: str) -> str:
        side = 220 * (amount / best) ** 0.5  # area, not width, follows the money
        return (f'<figure><i style="width:{side:.0f}px;height:{side:.0f}px;background:{colour}">'
                f'</i><strong>{money(amount)}</strong><figcaption>{text}</figcaption></figure>')

    st.markdown('<div class="squares">'
                + square(CONTACT_COST, AMBER, "what one offer costs")
                + square(risk, INK, "average 90-day spend of the 200 most likely to leave")
                + square(best, ACCENT, "average 90-day spend of the expected-profit 200")
                + "</div>", unsafe_allow_html=True)
    st.caption("Areas are drawn to scale.")
    st.markdown(
        "**Churn here means** no purchase in the 90 days after the scoring date "
        f"({TEST_CUTOFF:%d %B %Y}), for customers who had bought at least once in the 180 days "
        "before it.")
    next_step("who", "change the assumptions")
    footer()


def who_to_contact() -> None:
    st.title("The list to contact")
    st.markdown('<p class="lead">Move an assumption and the list updates. None of these four '
                'numbers comes from the data.</p>', unsafe_allow_html=True)
    defaults = {"budget": BUDGET, "cost": CONTACT_COST, "save": round(SAVE_RATE * 100),
                "margin": round(MARGIN * 100)}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    controls, results = st.columns([1, 2.3], gap="large")
    with controls, st.container(border=True):
        budget = st.slider("Customers to contact", 10, 1000, step=10, key="budget")
        contact_cost = st.slider("Cost per contact (£)", 0.0, 50.0, step=0.5, key="cost")
        save_rate = st.slider("Save rate: would-be churners the offer keeps (%)", 1, 60,
                              key="save") / 100
        margin = st.slider("Profit margin (%)", 5, 70, key="margin") / 100
        st.button("Reset to the starting assumptions", width="stretch",
                  on_click=lambda: st.session_state.update(defaults))

    ranked = rank(customers, "expected_profit", save_rate, margin, contact_cost)
    top = ranked.head(budget)
    losing = int((top["expected_profit"] < 0).sum())
    with results:
        st.markdown(
            f'<p class="statement">The model expects <b>{money(top["expected_profit"].sum())}</b> '
            f'from this list of {budget:,}. In all, <b>{int((ranked["expected_profit"] > 0).sum()):,}'
            f'</b> customers are worth contacting. The people on this list have a '
            f'<b>{top["probability"].mean():.0%}</b> average churn risk.</p>',
            unsafe_allow_html=True)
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

    first, second = st.columns(2, gap="large")
    with first:
        st.subheader(f"Which way of choosing {budget:,} customers earns most?")
        st.caption("Scored with what really happened in the 90 days after the scoring date. A "
                   "live campaign could not know this in advance.")
        profit_bars(method_profits(customers, budget, contact_cost, save_rate, margin))
    with second:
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
        figure.add_vline(x=budget, line_dash="dash", line_color=INK, line_width=1)
        show(figure, "Customers contacted", "Simulated profit (£)", 420)
        steps = [n for n in (50, 100, 200, 400, 800, len(curves)) if n <= len(curves)]
        data_table("Profit at a few list sizes, as a table", pd.DataFrame(
            [{"Customers contacted": n,
              **{METHODS[m]: money(curves[m].iloc[n - 1]) for m in styles}} for n in steps]))
    next_step("customer", "look at one customer")
    footer()


def customer_view() -> None:
    st.title("One customer")
    ranked = rank(customers, "expected_profit").reset_index(drop=True)
    ids = ranked["customer_id"].astype(int).tolist()
    st.session_state.setdefault("customer", ids[0])

    def move(step: int) -> None:
        at = ids.index(st.session_state["customer"])
        st.session_state["customer"] = ids[(at + step) % len(ids)]

    side, evidence = st.columns([1, 2.2], gap="large")
    with side:
        customer_id = st.selectbox("Customer ID (listed by expected profit, best first)", ids,
                                   key="customer")
        previous, following = st.columns(2)
        previous.button("Higher ranked", on_click=move, args=(-1,), width="stretch")
        following.button("Lower ranked", on_click=move, args=(1,), width="stretch")
        position = ids.index(customer_id)
        row = ranked.iloc[position]
        risk = round(row["probability"] * 100)
        squares = "".join(f'<i class="{"on" if n < risk else ""}"></i>' for n in range(100))
        facts([(f"{row['probability']:.0%}", "predicted churn risk")])
        st.markdown(f'<div class="hundred" aria-hidden="true">{squares}</div>',
                    unsafe_allow_html=True)
        facts([(money(row["value"]), "average spend per 90 days"),
               (money(row["expected_profit"]), "expected profit of contacting"),
               (f"{position + 1:,} of {len(ids):,}", "rank by expected profit")])

    with evidence:
        st.subheader("Main reasons for this risk estimate")
        contributions = explanations.loc[customer_id]
        strongest = contributions.abs().sort_values(ascending=False).head(5)
        lines = ""
        for feature, size in strongest.items():
            up = contributions[feature] > 0
            width = 50 * size / strongest.iloc[0]
            lines += (f'<div class="reason"><span>{describe(feature, row[feature])}</span>'
                      f'<span class="axis" aria-hidden="true"><i class="{"up" if up else "down"}" '
                      f'style="width:{width:.1f}%"></i></span>'
                      f'<b>{"▲ raises" if up else "▼ lowers"}</b></div>')
        st.markdown(lines, unsafe_allow_html=True)
        st.caption(
            "These show how the model reached its number. They are not the reason a person "
            "stopped buying, and changing one of them would not necessarily change what the "
            "customer does. Related measures share credit, so a single line can look surprising.")

        with st.expander("What actually happened in the next 90 days"):
            st.write("No purchase: this customer churned." if row["churned"]
                     else "This customer bought again.")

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

    next_step("quality", "how far to trust this")
    footer()


def how_good() -> None:
    st.title("Can you trust it?")
    st.write(
        f"Tested on {test['customers']:,} customers at {TEST_CUTOFF:%d %B %Y}, a date no "
        f"model was fitted or chosen on. {test['churn_rate']:.0%} of them churned.")

    models = test["models"]
    st.divider()
    st.header("Better than the simple rule")
    lines = "".join(
        f'<div class="{"on" if on else ""}"><span>{label}</span><span><i style="--share:{value:.3f}">'
        f'</i></span><strong>{value:.3f}</strong></div>'
        for label, value, on in [
            (MODEL_NAMES[chosen], models[chosen]["roc_auc"], True),
            ("Days since last purchase", models["simple_rule"]["roc_auc"], False),
            ("Guessing", 0.5, False)])
    st.markdown(f'<div class="compare">{lines}</div>', unsafe_allow_html=True)
    st.caption("ROC-AUC, where 1 is a perfect ranking. Bars start at zero.")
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

    st.divider()
    claim, proof = st.columns([1, 2], gap="large")
    with claim:
        st.header("It overstates risk before Christmas")
        st.write(f"It predicted {test['mean_predicted_probability']:.0%} churn on average and "
                 f"{test['churn_rate']:.0%} happened: in that season more customers than usual come back.")
    with proof:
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
    st.divider()
    claim, proof = st.columns([1, 2], gap="large")
    with claim:
        st.header("It finds leavers sooner")
        st.write(f"In its top 200, {models[chosen]['precision_at_200']:.0%} did leave. The simple rule "
                 f"manages {models['simple_rule']['precision_at_200']:.0%}.")
    with proof:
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
    st.divider()
    claim, proof = st.columns([1, 2], gap="large")
    with claim:
        st.header("What it relies on")
        st.write("How much each measure moves the estimate, on average. This describes the model, "
                 "not why anyone left.")
    with proof:
        importance = metrics["feature_importance"]
        top = list(importance)[:8][::-1]
        show(go.Figure(go.Bar(x=[importance[f] for f in top], y=[LABELS[f] for f in top],
                              orientation="h", marker_color=ACCENT)),
             "Average SHAP size (log-odds)", "", 340)
    st.divider()
    low, high = business["simulated_profit_intervals_95"]["expected_profit"]
    st.header("What it cannot tell you")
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
                'needed thought, what was chosen instead of what, and what is still weak.</p>',
                unsafe_allow_html=True)

    def entry(title: str, text: str, extra: str = "") -> None:
        st.markdown(f'<div class="entry"><h3>{title}</h3><div><p>{text}</p>{extra}</div></div>',
                    unsafe_allow_html=True)

    entry("The goal", "Not to predict churn for its own sake, but to choose who receives a "
          "limited number of offers and to say what that choice might be worth.")
    raw = cleaning["rows_raw"]
    bars = "".join(
        f'<div><i style="--share:{cleaning[key] / raw:.3f}"></i>'
        f'<span><b class="fig">{cleaning[key]:,}</b> {text}</span></div>'
        for key, text in [("rows_raw", "rows in the raw file"),
                          ("rows_purchases", "purchase rows after cleaning")])
    entry("Cleaning the sales", "The bars are drawn to scale.",
          f'<div class="funnel">{bars}<span>{cleaning["customers_with_a_purchase"]:,} customers '
          'with a purchase</span></div>')
    entry("Nothing says who left", "A shop has no cancel button, so churn had to be defined: "
          f"90 days without a purchase. {metrics['purchase_gaps']['share_within_90_days']:.0%} of "
          "the gaps between purchase days are 90 days or shorter.")
    entry("The future must not leak in", "Features read only rows before each cutoff date, and "
          "a test adds fake future purchases to prove nothing changes. The split is by time, not "
          "at random, because a random split learns from the future.")
    entry("Results drifted between runs", "Removing duplicates returned rows in no fixed order, "
          "and one model is sensitive to order. Sorting the rows made every run identical.")
    entry("The simpler model won", "Logistic regression instead of LightGBM, which was ahead "
          f"by only {validation['lightgbm_minus_logistic_roc_auc']:.3f} on validation.")
    entry("Rank by money, not risk", "Expected profit instead of churn probability, because "
          "risk ignores what a customer is worth.")
    entry("What I would improve", "Run an A/B test to replace the assumed save rate with a "
          "measured one. Test on a second season, not only the run-up to Christmas. Subtract "
          "cancellations from customer value.")
    st.link_button("Read the code and the study guide", REPO)
    next_step("overview", "back to the 200")
    footer()


PAGES = {
    "overview": st.Page(overview, title="The 200", default=True),
    "who": st.Page(who_to_contact, title="The list", url_path="who-to-contact"),
    "customer": st.Page(customer_view, title="One customer", url_path="customer-view"),
    "quality": st.Page(how_good, title="Can you trust it?", url_path="how-good-is-it"),
    "made": st.Page(how_made, title="How it was made", url_path="how-it-was-made"),
}
current = st.navigation(list(PAGES.values()), position="hidden")
with st.container(key="topbar", horizontal=True):
    for number, page in enumerate(PAGES.values(), 1):
        with st.container(key="here" if page.url_path == current.url_path else f"nav{number}",
                          width="content"):
            st.page_link(page, label=page.title, width="content")
current.run()
