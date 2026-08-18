import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import date

# -----------------------------------
# Page Config
# -----------------------------------

st.set_page_config(
    page_title="SKU Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

# -----------------------------------
# Load Models (cached so files aren't reloaded on every interaction)
# -----------------------------------

@st.cache_resource
def load_artifacts():
    rf_base = joblib.load("rf_base.pkl")
    stacked_model = joblib.load("stacked_model.pkl")
    encoders = joblib.load("label_encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")

    try:
        warehouse_freq = joblib.load("warehouse_freq.pkl")
    except FileNotFoundError:
        warehouse_freq = None

    return rf_base, stacked_model, encoders, feature_columns, warehouse_freq


try:
    rf_base, stacked_model, encoders, feature_columns, warehouse_freq = load_artifacts()
except Exception as e:
    st.error(f"Unable to load model files.\n\n{e}")
    st.stop()

# -----------------------------------
# Title
# -----------------------------------

st.title("📦 SKU-Level Demand Forecasting")
st.write(
    "Predict future SKU demand using the trained Stacked (Random Forest + "
    "Gradient Boosting) model."
)

# -----------------------------------
# Inputs
# -----------------------------------

with st.sidebar:
    st.header("Enter Logistics Details")

    st.subheader("Warehouse & Product")
    warehouse_id = st.text_input("Warehouse ID", "WH007")
    product_category = st.selectbox(
        "Product Category",
        ["Apparel", "Electronics", "Furniture", "Books", "FMCG"]
    )
    region = st.selectbox("Region", ["North", "South", "East", "West", "Central"])
    city = st.text_input("City", "Kolkata")

    st.subheader("Order & Pricing")
    units_ordered = st.number_input("Units Ordered", min_value=1, value=275)
    unit_price = st.number_input("Unit Price (INR)", min_value=0.0, value=282.57)
    inventory_level = st.number_input("Inventory Level", min_value=0, value=7471)

    st.subheader("Shipment & Delivery")
    shipment_mode = st.selectbox("Shipment Mode", ["Road", "Rail", "Air", "Sea"])
    lead_time_days = st.number_input("Lead Time Days", min_value=0, value=40)
    promised_delivery_days = st.number_input("Promised Delivery Days", min_value=0, value=5)
    actual_delivery_days = st.number_input("Actual Delivery Days", min_value=0, value=8)
    delivery_delayed = st.selectbox("Delivery Delayed", [0, 1])
    fuel_cost_per_km = st.number_input("Fuel Cost per KM", min_value=0.0, value=18.54)
    distance_km = st.number_input("Distance (KM)", min_value=0.0, value=1890.3)
    weather_condition = st.selectbox(
        "Weather Condition", ["Clear", "Cloudy", "Rainy", "Storm", "Fog"]
    )

    st.subheader("Order Date")
    order_date = st.date_input("Order Date", value=date(2020, 2, 8))

    with st.expander("Advanced: recent demand history (optional)"):
        st.caption(
            "These improve accuracy if known. If you don't have them, "
            "reasonable defaults are pre-filled from Units Ordered."
        )
        demand_lag_1 = st.number_input(
            "Previous Order's Demand (same category)",
            min_value=0.0, value=float(units_ordered)
        )
        demand_rolling_mean_7 = st.number_input(
            "7-Order Rolling Mean Demand",
            min_value=0.0, value=float(units_ordered)
        )
        demand_rolling_std_7 = st.number_input(
            "7-Order Rolling Std Dev of Demand",
            min_value=0.0, value=0.0
        )

# -----------------------------------
# Prediction
# -----------------------------------

if st.button("Predict Demand", type="primary"):

    year = order_date.year
    month = order_date.month
    day = order_date.day
    day_of_week = order_date.weekday()
    is_weekend = int(day_of_week in [5, 6])

    sample = pd.DataFrame({
        "warehouse_id": [warehouse_id],
        "product_category": [product_category],
        "region": [region],
        "city": [city],
        "shipment_mode": [shipment_mode],
        "units_ordered": [units_ordered],
        "unit_price_inr": [unit_price],
        "inventory_level": [inventory_level],
        "lead_time_days": [lead_time_days],
        "promised_delivery_days": [promised_delivery_days],
        "actual_delivery_days": [actual_delivery_days],
        "fuel_cost_per_km": [fuel_cost_per_km],
        "distance_km": [distance_km],
        "weather_condition": [weather_condition],
        "delivery_delayed": [delivery_delayed],
        "year": [year],
        "month": [month],
        "day": [day],
        "day_of_week": [day_of_week],
        "is_weekend": [is_weekend],
        "demand_lag_1": [demand_lag_1],
        "demand_rolling_mean_7": [demand_rolling_mean_7],
        "demand_rolling_std_7": [demand_rolling_std_7],
    })

    try:
        for col, le in encoders.items():
            if col == "warehouse_id":
                continue
            if col not in sample.columns:
                continue

            value = sample[col].iloc[0]
            if value in le.classes_:
                sample[col] = le.transform(sample[col])
            else:
                fallback = le.classes_[0]
                sample[col] = le.transform([fallback])

        if warehouse_freq is not None and warehouse_id in warehouse_freq.index:
            sample["warehouse_freq"] = warehouse_freq[warehouse_id]
        else:
            sample["warehouse_freq"] = 0

        missing = set(feature_columns) - set(sample.columns)
        if missing:
            st.error(f"Missing required features: {missing}")
            st.stop()

        sample = sample[feature_columns]

        rf_prediction = rf_base.predict(sample)

        sample_stack = sample.copy()
        sample_stack["rf_prediction"] = rf_prediction

        prediction = stacked_model.predict(sample_stack)[0]

        st.success(f"Predicted Demand Forecast Units: **{prediction:.2f}**")

        # -----------------------------------
        # Metrics row
        # -----------------------------------
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Demand", f"{prediction:.0f} units")
        col2.metric("Current Inventory", f"{inventory_level:,} units")
        gap = inventory_level - prediction
        col3.metric(
            "Inventory vs. Predicted Demand",
            f"{gap:,.0f} units",
            delta=f"{'Surplus' if gap >= 0 else 'Shortfall'}"
        )

        st.divider()
        viz_col1, viz_col2 = st.columns(2)

        # -----------------------------------
        # Gauge: predicted demand vs inventory capacity
        # -----------------------------------
        with viz_col1:
            max_range = max(inventory_level, prediction) * 1.3
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prediction,
                delta={"reference": inventory_level, "increasing": {"color": "#d62728"}},
                title={"text": "Predicted Demand vs. Inventory"},
                gauge={
                    "axis": {"range": [0, max_range]},
                    "bar": {"color": "#1f77b4"},
                    "steps": [
                        {"range": [0, inventory_level], "color": "#d4f1d4"},
                        {"range": [inventory_level, max_range], "color": "#f9d5d3"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.85,
                        "value": inventory_level,
                    },
                }
            ))
            fig_gauge.update_layout(height=350)
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.caption("Black line = current inventory level. Bar in the red zone means a likely stockout.")

        # -----------------------------------
        # Bar: RF vs Stacked model prediction
        # -----------------------------------
        with viz_col2:
            model_compare_df = pd.DataFrame({
                "Model": ["Random Forest", "Stacked (RF + GB)"],
                "Predicted Demand": [rf_prediction[0], prediction]
            })
            fig_compare = px.bar(
                model_compare_df,
                x="Model",
                y="Predicted Demand",
                color="Model",
                text_auto=".1f",
                title="Prediction by Model"
            )
            fig_compare.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_compare, use_container_width=True)
            st.caption("The stacked model's prediction is used as the final output above.")

        # -----------------------------------
        # Input snapshot: numeric fields at a glance
        # -----------------------------------
        st.subheader("Input Snapshot")
        snapshot_df = pd.DataFrame({
            "Field": [
                "Units Ordered", "Unit Price (INR)", "Inventory Level",
                "Lead Time (days)", "Promised Delivery (days)",
                "Actual Delivery (days)", "Fuel Cost/KM", "Distance (KM)"
            ],
            "Value": [
                units_ordered, unit_price, inventory_level,
                lead_time_days, promised_delivery_days,
                actual_delivery_days, fuel_cost_per_km, distance_km
            ]
        })
        fig_snapshot = px.bar(
            snapshot_df, x="Value", y="Field", orientation="h",
            title="Input Values (Numeric Fields)"
        )
        fig_snapshot.update_layout(height=400)
        st.plotly_chart(fig_snapshot, use_container_width=True)

        # -----------------------------------
        # Download
        # -----------------------------------
        result_df = sample.copy()
        result_df["predicted_demand"] = prediction
        st.download_button(
            "Download Prediction (CSV)",
            result_df.to_csv(index=False).encode("utf-8"),
            file_name="demand_prediction.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")