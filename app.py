import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Tesla Stock Price Prediction",
    layout="centered"
)

st.title("📈 Tesla Stock Price Prediction")
st.write("Deep Learning based Time-Series Forecasting using SimpleRNN and LSTM")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("TSLA.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    return df

df = load_data()

# -------------------------------
# Feature Selection & Scaling
# -------------------------------
close_price = df[['Close']]

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_close = scaler.fit_transform(close_price)

WINDOW_SIZE = 60

# -------------------------------
# Sidebar - Model Selection
# -------------------------------
st.sidebar.header("⚙️ Settings")

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["SimpleRNN", "LSTM"]
)

if model_choice == "SimpleRNN":
    model = load_model("simple_rnn_model.keras")
else:
    model = load_model("lstm_model.keras")

days = st.sidebar.selectbox(
    "Days to Predict",
    [1, 5, 10]
)

# -------------------------------
# Forecast Function
# -------------------------------
def forecast_future(model, last_sequence, days):
    future = []
    seq = last_sequence.copy()

    for _ in range(days):
        pred = model.predict(
            seq.reshape(1, WINDOW_SIZE, 1),
            verbose=0
        )
        future.append(pred[0, 0])
        seq = np.append(seq[1:], pred)

    return scaler.inverse_transform(
        np.array(future).reshape(-1, 1)
    )

# -------------------------------
# Prediction Button
# -------------------------------
if st.sidebar.button("🔮 Predict"):
    last_60_days = scaled_close[-WINDOW_SIZE:]
    predictions = forecast_future(model, last_60_days, days)

    st.subheader(f"📊 Predicted Closing Price (Next {days} Day(s))")
    st.write(predictions)

    # Plot Predictions
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(predictions, marker='o')
    ax.set_title("Future Stock Price Prediction")
    ax.set_xlabel("Days Ahead")
    ax.set_ylabel("Price (USD)")
    st.pyplot(fig)

# -------------------------------
# Show Historical Data
# -------------------------------
st.subheader("📉 Historical Closing Price")
st.line_chart(close_price)

# -------------------------------
# Footer
# -------------------------------
st.markdown(
    """
    **Model Note:**  
    SimpleRNN and LSTM models were trained and evaluated.  
    The deployed model can be switched dynamically for comparison.
    """
)
