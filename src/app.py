import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

st.set_page_config(
    page_title="Time Series Forecasting & Anomaly Detection",
    layout="wide"
)

st.title("📈 Time Series Forecasting & Anomaly Detection")
st.write("Forecasting daily order volume and detecting abnormal behavior.")

# Data Generation

np.random.seed(42)
days = 365
dates = pd.date_range(start="2024-01-01", periods=days)

trend = np.linspace(50, 120, days)
seasonality = 15 * np.sin(2 * np.pi * dates.dayofweek / 7)
noise = np.random.normal(0, 8, days)

orders = trend + seasonality + noise

# Inject anomalies
anomaly_idx = np.random.choice(days, 8, replace=False)
orders[anomaly_idx] += np.random.choice([40, -35], size=8)

data = pd.DataFrame({"date": dates, "orders": orders}).set_index("date")

# Train/Test Split

train = data.iloc[:-30]
test = data.iloc[-30:]

# ARIMA Model

model = ARIMA(train["orders"], order=(2, 1, 2))
model_fit = model.fit()

forecast = model_fit.forecast(steps=30)

# Evaluation

rmse = np.sqrt(mean_squared_error(test["orders"], forecast))
mape = mean_absolute_percentage_error(test["orders"], forecast)

# Anomaly Detection

data["forecast"] = model_fit.predict(start=1, end=len(data))
data["residual"] = data["orders"] - data["forecast"]

threshold = 3 * data["residual"].std()
data["anomaly"] = np.abs(data["residual"]) > threshold

# Dashboard Metrics

col1, col2, col3 = st.columns(3)
col1.metric("RMSE", f"{rmse:.2f}")
col2.metric("MAPE", f"{mape:.2%}")
col3.metric("Anomalies Detected", int(data["anomaly"].sum()))

# Forecast Plot

st.subheader("30-Day Forecast")
fig1, ax1 = plt.subplots(figsize=(10,4))
ax1.plot(train.index, train["orders"], label="Train")
ax1.plot(test.index, test["orders"], label="Actual")
ax1.plot(test.index, forecast, label="Forecast", linestyle="--")
ax1.legend()
st.pyplot(fig1)

# Anomaly Plot

st.subheader("Anomaly Detection")
fig2, ax2 = plt.subplots(figsize=(10,4))
ax2.plot(data.index, data["orders"], label="Orders")
ax2.scatter(
    data[data["anomaly"]].index,
    data[data["anomaly"]]["orders"],
    color="red",
    label="Anomaly"
)
ax2.legend()
st.pyplot(fig2)

# Business Interpretation

st.subheader("Business Interpretation")
st.write("""
- Forecasts support inventory and staffing planning  
- Anomalies may indicate campaigns, outages, or data issues  
- Recommend alerting ops teams when residuals exceed threshold
""")
