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
from src.targeting import METHODS, method_profits, profit_curves, rank
from src.wording import LABELS, describe

INK, PALE, TOMATO = "#163A2B", "#8FA295", "#AE2E17"
FIELDS = {"": "#F6DDD8", "who-to-contact": "#F6E6A8", "customer-view": "#D3E3F1",
          "how-good-is-it": "#DBE7CF"}
REPO = "https://github.com/Abhinav1241/customer-churn"
MODEL_NAMES = {
    "simple_rule": "Simple rule (days since last purchase)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
}

st.set_page_config(page_title="Which 200 customers?", layout="centered")

STYLE = """
<style>
.stApp {background: FIELD;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 820px; padding: 3.9rem 1.25rem 3rem;}
[data-testid="stHeaderActionElements"] {display: none;}
h1, h2, h3 {font-weight: 400 !important; text-align: center; text-wrap: balance;}
h1 {font-size: clamp(2.2rem, 5.6vw, 3.4rem) !important; line-height: 1.08 !important;
    letter-spacing: -0.015em; padding: 1rem 0 .5rem !important;}
h2 {font-size: clamp(1.7rem, 4vw, 2.4rem) !important; padding-top: 3rem !important;}
h3 {font-size: 1.4rem !important; padding-top: 2rem !important;}
.intro {font-size: 1.15rem; text-align: center; max-width: 34rem; text-wrap: balance;
        margin: 0 auto 1rem !important;}
.serif {font-family: "Young Serif", Georgia, serif;}

/* a masthead: name in the middle, pages beneath */
.masthead {font: 400 1.25rem "Young Serif", Georgia, serif; text-align: center;}
.st-key-pages {justify-content: center; gap: .2rem 1.6rem; border-top: 2px solid #163A2B;
               border-bottom: 2px solid #163A2B; padding: .1rem 0;}
.st-key-pages > div {flex: 0 0 auto !important; width: auto !important;}
.st-key-pages a {min-height: 44px; padding: .4rem .2rem; background: transparent !important;}
.st-key-here a p {font-weight: 800; text-decoration: underline; text-underline-offset: 6px;
                  text-decoration-thickness: 3px;}

/* dotted-leader lists */
.menu {max-width: 34rem; margin: .6rem auto 1rem;}
.menu div {display: flex; align-items: baseline; gap: .6rem; padding: .35rem 0;}
.menu i {flex: 1; border-bottom: 3px dotted #163A2B; opacity: .3;}
.menu strong {font: 400 1.35rem "Young Serif", Georgia, serif; white-space: nowrap;}

.saying {font: 400 clamp(1.4rem, 3.4vw, 1.9rem)/1.45 "Young Serif", Georgia, serif;
         text-align: center; margin: 1.6rem auto !important; max-width: 38rem; text-wrap: balance;}
.saying b {font-weight: 400; border-bottom: 4px solid #163A2B;}

/* reasons read as sentences */
.reason {display: flex; justify-content: space-between; align-items: center; gap: 1rem;
         padding: .8rem 0; border-bottom: 2px solid rgba(22, 58, 43, .18);}
.reason em {font-style: normal; font-weight: 800; white-space: nowrap; border: 2px solid #163A2B;
            border-radius: 99px; padding: .1rem .85rem;}
.reason em.up {background: #163A2B; color: #FFFBF6;}

.stButton button, .stDownloadButton button {min-height: 46px; border-width: 2px;
                                            background: transparent;}
.st-key-onward {align-items: center; margin-top: 2.6rem;}
.st-key-onward a {min-height: 54px; background: #163A2B !important; border-radius: 99px;
                  padding: .6rem 2rem;}
.st-key-onward a p {color: #FFFBF6; font-weight: 800;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: #40574B !important; opacity: 1 !important; text-align: center;}
.footer {margin-top: 3.5rem; padding-top: 1rem; border-top: 2px solid #163A2B;
         font-size: .85rem; text-align: center; color: #40574B;}
a:focus-visible, button:focus-visible {outline: 3px solid #163A2B !important; outline-offset: 2px;}
@media (max-width: 640px) { .st-key-pages {gap: 0 .8rem !important;} .st-key-pages a p {font-size: .86rem;}
                             .st-key-pages a {padding-left: 0; padding-right: 0; margin: 0;} }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {animation: none !important; transition: none !important;}
}
</style>
"""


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


def menu(items: list) -> None:
    """Name, dotted leader, figure."""
    lines = "".join(f"<div><span>{name}</span><i></i><strong>{value}</strong></div>"
                    for name, value in items)
    st.markdown(f'<div class="menu">{lines}</div>', unsafe_allow_html=True)


def intro(text: str) -> None:
    st.markdown(f'<p class="intro">{text}</p>', unsafe_allow_html=True)


def show(figure: go.Figure, x_title: str, y_title: str, height: int = 340) -> None:
    figure.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=14, family="Karla, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=x_title, showgrid=False, linecolor=INK, automargin=True, fixedrange=True),
        yaxis=dict(title=y_title, gridcolor="rgba(22,58,43,0.14)", zerolinecolor=INK,
                   automargin=True, fixedrange=True),
    )
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def data_table(label: str, table: pd.DataFrame) -> None:
    """The plain version of a chart, for screen readers and anyone who prefers numbers."""
    with st.expander(label):
        st.dataframe(table, hide_index=True, width="stretch")


def next_step(page: str, label: str) -> None:
    with st.container(key="onward"):
        st.page_link(PAGES[page], label=label, width="content")


def footer() -> None:
    st.markdown(
        '<div class="footer">Data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine '
        'Learning Repository. <a href="https://doi.org/10.24432/C5CG6D">'
        'doi.org/10.24432/C5CG6D</a>. Licensed under CC BY 4.0. A portfolio project, not work '
        'done for the retailer. All profit figures are simulated.<br>Made by Abhinav Awasthi. '
        f'<a href="{REPO}">Read the code on GitHub</a>.</div>',
        unsafe_allow_html=True)


# ---- pages -----------------------------------------------------------------

def overview() -> None:
    st.title("Two hundred offers. Who deserves one?")
    intro("A shop wants to win back customers before they leave. It can only write to 200 of "
          "them. Pick how to choose, then see what really happened.")

    st.iframe(field_html(customers), height="content")

    low, high = business["simulated_profit_intervals_95"]["expected_profit"]
    st.header("The loudest signal is the wrong one")
    st.markdown(
        '<p class="saying">People most likely to leave spend very little. Writing to them '
        'costs more than keeping them is worth.</p>', unsafe_allow_html=True)
    menu([
        ("What one offer costs", money(CONTACT_COST)),
        ("The riskiest 200 spend, on average",
         money(business["selection"]["highest_risk"]["average_value_pounds"])),
        ("The best-profit 200 spend, on average",
         money(business["selection"]["expected_profit"]["average_value_pounds"])),
    ])
    st.caption(
        f"Spend is per 90 days. Cost, save rate and margin are assumptions: no past campaign is "
        f"recorded. The 95% interval for the best rule is {money(low)} to {money(high)}. "
        f"Leaving means no purchase in the 90 days after {TEST_CUTOFF:%d %B %Y}.")
    data_table("All five results as a table", pd.DataFrame([
        {"Rule": METHODS[m],
         "Churners among the 200": str(business["selection"].get(m, {}).get(
             "churners_contacted", f"about {BUDGET * test['churn_rate']:.0f}")),
         "Simulated profit": money(v)}
        for m, v in sorted(business["simulated_profit"].items(), key=lambda item: -item[1])]))
    next_step("who", "Write your own list")
    footer()


def who_to_contact() -> None:
    st.title("Your list")
    intro("Change what you believe about the offer. The names change with you.")
    defaults = {"budget": BUDGET, "cost": CONTACT_COST, "save": round(SAVE_RATE * 100),
                "margin": round(MARGIN * 100)}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    left, right = st.columns(2, gap="large")
    budget = left.slider("How many letters", 10, 1000, step=10, key="budget")
    contact_cost = right.slider("Cost of each (£)", 0.0, 50.0, step=0.5, key="cost")
    save_rate = left.slider("Leavers an offer keeps (%)", 1, 60, key="save") / 100
    margin = right.slider("Profit margin (%)", 5, 70, key="margin") / 100
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.button("Back to the starting assumptions",
                  on_click=lambda: st.session_state.update(defaults))

    ranked = rank(customers, "expected_profit", save_rate, margin, contact_cost)
    top = ranked.head(budget)
    losing = int((top["expected_profit"] < 0).sum())
    st.markdown(
        f'<p class="saying">Write to these <b>{budget:,}</b> and the model expects '
        f'<b>{money(top["expected_profit"].sum())}</b>.</p>', unsafe_allow_html=True)
    menu([("Customers worth writing to",
           f"{int((ranked['expected_profit'] > 0).sum()):,}"),
          ("Average risk of leaving on this list", f"{top['probability'].mean():.0%}")])
    if losing:
        st.warning(f"{losing:,} of these {budget:,} letters are expected to lose money. "
                   "Under these assumptions a shorter list would do better.")

    table = pd.DataFrame({
        "Rank": np.arange(1, len(top) + 1),
        "Customer ID": top["customer_id"].astype(int).astype(str),
        "Churn risk (%)": (top["probability"] * 100).round(0),
        "Value per 90 days (£)": top["value"].round(0),
        "Expected profit (£)": top["expected_profit"].round(2),
        "Days since last purchase": top["recency_days"].astype(int),
    })
    st.dataframe(table, hide_index=True, width="stretch", height=390)
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.download_button("Download this list (CSV)",
                           table.to_csv(index=False).encode("utf-8-sig"),
                           file_name="customers_to_contact.csv", mime="text/csv")

    st.header("Five ways to choose, side by side")
    st.caption("Scored with what really happened afterwards. A live campaign could not know "
               "this in advance.")
    profits = method_profits(customers, budget, contact_cost, save_rate, margin)
    menu([(METHODS[m], money(v)) for m, v in sorted(profits.items(), key=lambda item: -item[1])])

    st.header("What if the list were longer?")
    curves = profit_curves(customers, contact_cost, save_rate, margin)
    figure = go.Figure()
    styles = {"random": (PALE, "dot"), "longest_since_purchase": (PALE, "solid"),
              "highest_spend": (INK, "dot"), "highest_risk": (TOMATO, "solid"),
              "expected_profit": (INK, "solid")}
    for method, (colour, dash) in styles.items():
        figure.add_trace(go.Scatter(
            x=curves["contacted"], y=curves[method], name=METHODS[method],
            line=dict(color=colour, dash=dash, width=4 if method == "expected_profit" else 2)))
    figure.add_vline(x=budget, line_dash="dash", line_color=INK, line_width=1)
    show(figure, "Customers contacted", "Simulated profit (£)", 460)
    steps = [n for n in (50, 100, 200, 400, 800, len(curves)) if n <= len(curves)]
    data_table("The same, as a table", pd.DataFrame(
        [{"Customers contacted": n,
          **{METHODS[m]: money(curves[m].iloc[n - 1]) for m in styles}} for n in steps]))
    next_step("customer", "Meet one of them")
    footer()


def customer_view() -> None:
    ranked = rank(customers, "expected_profit").reset_index(drop=True)
    ids = ranked["customer_id"].astype(int).tolist()
    st.session_state.setdefault("customer", ids[0])

    def move(step: int) -> None:
        at = ids.index(st.session_state["customer"])
        st.session_state["customer"] = ids[(at + step) % len(ids)]

    position = ids.index(st.session_state["customer"])
    row = ranked.iloc[position]
    st.title(f"Customer {st.session_state['customer']}")
    st.markdown(
        f'<p class="saying">There is a <b>{row["probability"]:.0%}</b> chance they will not '
        'come back.</p>', unsafe_allow_html=True)
    previous, picker, following = st.columns([1, 2, 1], vertical_alignment="bottom")
    previous.button("Previous", on_click=move, args=(-1,), width="stretch")
    customer_id = picker.selectbox("Customer ID (best expected profit first)", ids,
                                   key="customer")
    following.button("Next one", on_click=move, args=(1,), width="stretch")
    menu([("Spends, per 90 days", money(row["value"])),
          ("Writing to them is expected to make", money(row["expected_profit"])),
          ("Place on the list", f"{position + 1:,} of {len(ids):,}")])

    st.header("Why the model thinks so")
    contributions = explanations.loc[customer_id]
    lines = ""
    for feature in contributions.abs().sort_values(ascending=False).head(5).index:
        up = contributions[feature] > 0
        lines += (f'<div class="reason"><span>{describe(feature, row[feature])}</span>'
                  f'<em class="{"up" if up else "down"}">{"raises it" if up else "lowers it"}'
                  '</em></div>')
    st.markdown(lines, unsafe_allow_html=True)
    st.caption(
        "These show how the model reached its number. They are not the reason a person "
        "stopped buying, and changing one of them would not necessarily change what the "
        "customer does. Related measures share credit, so a single line can look surprising.")

    st.header("What they bought, and when")
    own = history[history["customer_id"] == customer_id]
    start = pd.Timestamp(TEST_CUTOFF) - pd.Timedelta(days=180)
    figure = go.Figure(go.Bar(
        x=own["day"], y=own["spend"], width=1000 * 60 * 60 * 24 * 5,
        marker_color=[INK if day >= start else PALE for day in own["day"]],
        customdata=own["units"],
        hovertemplate="%{x|%d %b %Y}<br>£%{y:,.2f}<br>%{customdata} units<extra></extra>"))
    # the same time span for everyone, so one purchase does not fill the whole chart
    figure.update_xaxes(range=[history["day"].min(), pd.Timestamp(TEST_CUTOFF)])
    show(figure, "Purchase date (dark: last 180 days)", "Spend (£)", 300)
    data_table("Purchases as a table", pd.DataFrame({
        "Date": own["day"].dt.strftime("%d %b %Y"), "Spend (£)": own["spend"].round(2),
        "Units": own["units"]}))
    with st.expander("What actually happened in the next 90 days"):
        st.write("No purchase: this customer churned." if row["churned"]
                 else "This customer bought again.")
    next_step("quality", "Should you believe this?")
    footer()


def how_good() -> None:
    models = test["models"]
    st.title("Should you believe it?")
    intro(f"Partly. It was checked on {test['customers']:,} customers at "
          f"{TEST_CUTOFF:%d %B %Y}, a date no model was fitted or chosen on. "
          f"{test['churn_rate']:.0%} of them left.")

    st.header("It beats the obvious shortcut")
    menu([(f"{MODEL_NAMES[chosen]}", f"{models[chosen]['roc_auc']:.3f}"),
          ("Days since last purchase", f"{models['simple_rule']['roc_auc']:.3f}"),
          ("Guessing", "0.500")])
    st.caption("ROC-AUC: 1 is a perfect ranking.")
    rows = []
    for name, scores in models.items():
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
    data_table("Every measure for all three", pd.DataFrame(rows))

    st.header("It is too gloomy before Christmas")
    intro(f"It expected {test['mean_predicted_probability']:.0%} to leave and "
          f"{test['churn_rate']:.0%} did: in that season more customers than usual come back.")
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect", mode="lines",
                                  line=dict(color=PALE, dash="dot")))
    for name, colour, symbol in [("validation", PALE, "circle"), ("test", INK, "diamond")]:
        points = test["calibration"][name]
        figure.add_trace(go.Scatter(
            x=[p["predicted"] for p in points], y=[p["actual"] for p in points],
            name=name.title(), mode="lines+markers", line=dict(color=colour, width=3),
            marker=dict(symbol=symbol, size=9)))
    show(figure, "Predicted chance of leaving", "Share that actually left", 400)
    data_table("Calibration as a table (test period, ten equal groups)", pd.DataFrame([
        {"Predicted": f"{p['predicted']:.0%}", "Actually churned": f"{p['actual']:.0%}",
         "Customers": p["customers"]} for p in test["calibration"]["test"]]))

    st.header("It finds leavers sooner")
    intro(f"Among its top 200, {models[chosen]['precision_at_200']:.0%} did leave. The "
          f"shortcut manages {models['simple_rule']['precision_at_200']:.0%}.")
    actual = customers["churned"].to_numpy()
    share = np.arange(1, len(actual) + 1) / len(actual) * 100
    figure = go.Figure(go.Scatter(x=[0, 100], y=[0, 100], name="Random",
                                  line=dict(color=PALE, dash="dot")))
    for name, score, colour in [("Days since last purchase", customers["recency_days"], PALE),
                                (MODEL_NAMES[chosen], customers["probability"], INK)]:
        order = np.argsort(-score.to_numpy(), kind="stable")
        found = np.cumsum(actual[order]) / actual.sum() * 100
        figure.add_trace(go.Scatter(x=share, y=found, name=name,
                                    line=dict(color=colour, width=3)))
    show(figure, "Customers contacted (%)", "Leavers found (%)", 400)

    st.header("What it looks at")
    importance = metrics["feature_importance"]
    top = list(importance)[:8]
    strongest = importance[top[0]]
    menu([(LABELS[f], f"{importance[f] / strongest:.0%}") for f in top])
    st.caption("Weight of each measure compared with the strongest one (average SHAP size). "
               "This describes the model, not why anyone left.")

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
    next_step("overview", "Back to the 200")
    footer()


PAGES = {
    "overview": st.Page(overview, title="The question", default=True),
    "who": st.Page(who_to_contact, title="Your list", url_path="who-to-contact"),
    "customer": st.Page(customer_view, title="One person", url_path="customer-view"),
    "quality": st.Page(how_good, title="The doubts", url_path="how-good-is-it"),
}
current = st.navigation(list(PAGES.values()), position="hidden")
st.markdown(STYLE.replace("FIELD", FIELDS[current.url_path]), unsafe_allow_html=True)
st.markdown('<div class="masthead">Which 200?</div>', unsafe_allow_html=True)
with st.container(key="pages", horizontal=True):
    for number, page in enumerate(PAGES.values()):
        with st.container(key="here" if page.url_path == current.url_path else f"page{number}",
                          width="content"):
            st.page_link(page, width="content")
current.run()
