

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import joblib

st.set_page_config(page_title="Context-Aware Pricing Simulator", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("artifacts/demand_model.pkl")
    encoder = joblib.load("artifacts/encoder.pkl")
    agg = pd.read_csv("artifacts/agg_weekly_context.csv", parse_dates=["Week"],
                      dtype={"StockCode": str})

    with open("artifacts/feature_config.txt") as f:
        lines = f.read().splitlines()
    num_features = eval(lines[0].split("=", 1)[1])
    cat_features = eval(lines[1].split("=", 1)[1])

    return model, encoder, agg, num_features, cat_features


model, encoder, agg, NUM_FEATURES, CAT_FEATURES = load_artifacts()


def build_features(d: pd.DataFrame) -> np.ndarray:
    return np.hstack([d[NUM_FEATURES].values, encoder.transform(d[CAT_FEATURES])])


def simulate_pricing(stock_code, country, month, n_points=50, price_range_factor=(0.5, 1.6)):
    subset = agg[(agg["StockCode"] == stock_code) & (agg["CountryGroup"] == country)]
    if subset.empty:
        subset = agg[agg["StockCode"] == stock_code]
    if subset.empty:
        return None, None

    ref = subset.iloc[-1]
    low = max(subset["Price"].quantile(0.05) * price_range_factor[0], 0.10)
    high = subset["Price"].quantile(0.95) * price_range_factor[1]
    price_grid = np.linspace(low, high, n_points)

    sim = pd.DataFrame({
        "Price": price_grid,
        "DiscountPct": (ref["ProductMedianPrice"] - price_grid) / ref["ProductMedianPrice"],
        "WeekendShare": ref["WeekendShare"],
        "IsHolidaySeason": 1 if month in (11, 12) else 0,
        "Month": month,
        "Quarter": (month - 1) // 3 + 1,
        "CountryGroup": country,
        "ProductCategory": ref["ProductCategory"],
    })

    X_sim = build_features(sim)
    sim["PredictedQuantity"] = np.clip(model.predict(X_sim), 0, None)
    sim["ExpectedRevenue"] = sim["Price"] * sim["PredictedQuantity"]

    best = sim.loc[sim["ExpectedRevenue"].idxmax()]
    return sim, best


st.sidebar.header("Choose a product & context")

product_lookup = (agg[["StockCode", "Description_x"]]
    .drop_duplicates("StockCode")
    .assign(label=lambda d: d["StockCode"] + " - " + d["Description_x"].str.title())
    .sort_values("label"))

label_to_code = dict(zip(product_lookup["label"], product_lookup["StockCode"]))
selected_label = st.sidebar.selectbox("Product", product_lookup["label"].tolist())
selected_code = label_to_code[selected_label]

countries = sorted(agg["CountryGroup"].unique().tolist())
selected_country = st.sidebar.selectbox("Country", countries,
                                         index=countries.index("United Kingdom")
                                         if "United Kingdom" in countries else 0)

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
selected_month_name = st.sidebar.selectbox("Month", month_names, index=11)
selected_month = month_names.index(selected_month_name) + 1

manual_price = st.sidebar.slider(
    "Or manually test a specific price (£)", 0.10, 100.0, 5.0, 0.10
)

# ---------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------
st.title("💷 Context-Aware Pricing Strategy Simulator")
st.caption(
    "Pick a product and a context (country + month). The model predicts "
    "demand across a range of candidate prices and recommends the price "
    "that maximizes expected revenue in that specific context."
)

sim, best = simulate_pricing(selected_code, selected_country, selected_month)

if sim is None:
    st.error("No sales history found for this product. Try another one.")
else:
    col1, col2, col3 = st.columns(3)
    col1.metric("Recommended Price", f"£{best['Price']:.2f}")
    col2.metric("Predicted Weekly Demand", f"{best['PredictedQuantity']:.0f} units")
    col3.metric("Expected Weekly Revenue", f"£{best['ExpectedRevenue']:.2f}")

    # Manual price comparison
    manual_row = sim.iloc[(sim["Price"] - manual_price).abs().argsort()[:1]]
    st.info(
        f"At your chosen price of **£{manual_price:.2f}**, predicted demand is "
        f"**{manual_row['PredictedQuantity'].values[0]:.0f} units/week**, giving expected "
        f"revenue of **£{manual_row['ExpectedRevenue'].values[0]:.2f}** — versus "
        f"**£{best['ExpectedRevenue']:.2f}** at the recommended price."
    )

    tab1, tab2 = st.tabs(["Revenue Curve", "Demand Curve"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sim["Price"], y=sim["ExpectedRevenue"],
                                 mode="lines", name="Expected revenue",
                                 line=dict(color="steelblue", width=3)))
        fig.add_trace(go.Scatter(x=[best["Price"]], y=[best["ExpectedRevenue"]],
                                 mode="markers", name="Recommended price",
                                 marker=dict(color="crimson", size=14, symbol="star")))
        fig.add_vline(x=manual_price, line_dash="dot", line_color="gray",
                      annotation_text="Your price")
        fig.update_layout(xaxis_title="Price (£)", yaxis_title="Expected Weekly Revenue (£)",
                          template="plotly_white", height=450)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=sim["Price"], y=sim["PredictedQuantity"],
                                  mode="lines", name="Predicted demand",
                                  line=dict(color="darkorange", width=3)))
        fig2.add_vline(x=manual_price, line_dash="dot", line_color="gray",
                       annotation_text="Your price")
        fig2.update_layout(xaxis_title="Price (£)", yaxis_title="Predicted Weekly Quantity",
                           template="plotly_white", height=450)
        st.plotly_chart(fig2, use_container_width=True)

    with st.expander("See raw simulation table"):
        st.dataframe(sim.style.format({"Price": "£{:.2f}",
                                        "PredictedQuantity": "{:.1f}",
                                        "ExpectedRevenue": "£{:.2f}",
                                        "DiscountPct": "{:.1%}"}))

st.sidebar.markdown("---")
st.sidebar.caption(
    "Model: XGBoost regressor trained on weekly StockCode × Country demand "
    "data, engineered from the UCI Online Retail transaction log."
)
