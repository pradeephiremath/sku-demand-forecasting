# 📦 SKU-Level Demand Forecasting: Logistics & Supply Chain Analysis

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg)
![XGBoost](https://img.shields.io/badge/Library-XGBoost-red.svg)
![Streamlit](https://img.shields.io/badge/Deployment-Streamlit-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end Machine Learning regression project built to forecast SKU-level product demand (`demand_forecast_units`) using historical supply chain, inventory, shipment, pricing, delivery, and weather data.

---

## Business Problem & Objectives

In logistics and supply chain operations, inaccurate demand forecasts lead to severe operational challenges:
* **Stockouts / Shortages:** Missed customer orders, lost revenue, and reduced brand trust.
* **Overstocking:** Inflated holding costs, capital lockup, and warehouse congestion.
* **Fulfillment Delays:** Suboptimal route planning and poor inventory allocation across distribution centers.

### **Core Objective:**
Develop a regression model that accurately forecasts future product demand (`demand_forecast_units`) at the SKU level, enabling proactive warehouse inventory planning and data-driven supply chain decision-making.

---

## Project Architecture & Pipeline

┌──────────────────────────────────────┐
│ Raw Logistics Dataset                │ (logistics_supply_chain_raw.csv)
└──────────────────┬───────────────────┘
│
▼
┌──────────────────────────────────────┐
│  Data Cleaning & Preprocessing       │ ➔ Deduplication, Imputation (computed on Train only),
└──────────────────┬───────────────────┘   Drop IDs (order_id, sku_id, carrier_id, flags)
│
▼
┌──────────────────────────────────────┐
│  Feature Engineering                 │ ➔ Temporal: year, month, day, day_of_week, is_weekend
└──────────────────┬───────────────────┘   Category Lags: demand_lag_1, rolling_mean_7, rolling_std_7
│
▼
┌──────────────────────────────────────┐
│  Chronological Split (2022-07-01)    │ ➔ Train: Orders before Jul 2022 | Test: Jul 2022 onwards
└──────────────────┬───────────────────┘   (Eliminates lookahead/temporal data leakage)
│
▼
┌──────────────────────────────────────┐
│  Categorical Encoding                │ ➔ LabelEncoder for low-cardinality features (fit on Train)
└──────────────────┬───────────────────┘   Frequency Encoding for warehouse_id
│
▼
┌──────────────────────────────────────┐
│  Stacked Ensemble (RF ➔ GB)          │ ➔ 5-Fold TimeSeriesSplit generates OOF 'rf_prediction'
└──────────────────┬───────────────────┘   Gradient Boosting trained on Enriched Features
│
▼
┌──────────────────────────────────────┐
│  Evaluation & Serialization          │ ➔ Evaluated on Test Set (MAE, MSE, RMSE, R²)
└──────────────────┬───────────────────┘   Export artifacts (models, encoders, feature columns)
│
▼
┌──────────────────────────────────────┐
│  Streamlit Deployment                │ ➔ Real-time demand inference dashboard
└──────────────────────────────────────┘


---

## Key Technical Highlights & Leakage Prevention

1. **Continuous Target Formulation:** Formulated as a regression problem targeting `demand_forecast_units`[cite: 1].
2. **Leakage-Free Time-Series Feature Engineering:**
   * Category-level lag (`demand_lag_1`) and rolling statistics (`demand_rolling_mean_7`, `demand_rolling_std_7`) are engineered using `.shift(1)` to ensure only strictly historical values are utilized[cite: 1].
3. **Strict Chronological Train-Test Split:**
   * **Cutoff Date:** `2022-07-01`[cite: 1]
   * Prevents future information from leaking into past training data, simulating real-world forecasting conditions[cite: 1].
   * Numerical medians and categorical modes for missing value imputation are calculated **exclusively on the training partition** and applied to the test partition[cite: 1].
4. **Out-of-Fold (OOF) Stacking Pipeline:**
   * **Base Model:** `RandomForestRegressor`[cite: 1]
   * **Meta Model:** `GradientBoostingRegressor`[cite: 1]
   * Out-of-fold predictions (`rf_prediction`) are generated across 5 folds using `TimeSeriesSplit` to prevent the meta-model from overfitting on in-sample base predictions[cite: 1].
5. **High-Cardinality Encoding:** Frequency encoding is applied to `warehouse_id` to provide dense frequency representations without causing dimensionality explosion[cite: 1].

---

## Benchmark Results & Model Comparison

Models were tested on unseen chronologically split test data (`order_date >= 2022-07-01`)[cite: 1]:

| Model | MAE | MSE | RMSE | $R^2$ Score |
| :--- | :--- | :--- | :--- | :--- |
| **Stacked Model (RF ➔ GB)** | **39.81** | **3053.40** | **55.26** | **0.8684** |
| **Gradient Boosting (Tuned)** | 39.88 | 3068.12 | 55.39 | 0.8677 |
| **XGBoost Regressor** | 40.12 | 3092.47 | 55.61 | 0.8667 |
| **Random Forest Regressor** | 40.45 | 3147.21 | 56.10 | 0.8643 |

> **Production Recommendation:** Standalone Gradient Boosting delivers near-identical performance ($R^2 \approx 0.868$) with lower inference latency and zero multi-model overhead, making it ideal for standard production deployment, while the Stacked Model serves as the highest-accuracy ensemble.

---

## Project Structure

```text
├── data/
│   └── logistics_supply_chain_raw.csv   # Historical logistics dataset
├── models/
│   ├── rf_base.pkl                      # Trained Random Forest base model
│   ├── stacked_model.pkl                # Trained Gradient Boosting meta-model
│   ├── label_encoders.pkl               # Fitted LabelEncoder objects
│   └── feature_columns.pkl              # Feature order list for inference
├── notebooks/
│   └── demand_forecasting.ipynb         # Full exploratory & training notebook
├── app.py                               # Streamlit web application for deployment
├── requirements.txt                     # Python dependencies
└── README.md                            # Project documentation

How to Run Locally
1. Clone the Repository
Bash
git clone [https://github.com/](https://github.com/)<your-username>/sku-demand-forecasting.git
cd sku-demand-forecasting
2. Set Up Virtual Environment & Dependencies
Bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
3. Run the Streamlit Application
Bash
streamlit run app.py

Business Value & Impact
Optimized Stock Levels: Minimizes excess safety stock while ensuring fulfillment readiness.

Proactive Warehouse Planning: Enables allocation of warehouse capacity based on category and regional forecasts.

Data-Driven SCM: Provides supply chain planners with reliable forecasting signals grounded in historical delivery, pricing, and operational data.