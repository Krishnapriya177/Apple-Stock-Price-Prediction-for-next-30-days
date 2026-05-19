import streamlit as st
import numpy as np
import pickle
import pandas as pd
from tensorflow.keras.models import load_model

# Load model & tools
model = load_model(r"C:\Users\krish\OneDrive\Desktop\ExcelR_Project_1\Apple-Stock-App\lstm_model.h5", compile=False)
scaler = pickle.load(open(r"C:\Users\krish\OneDrive\Desktop\ExcelR_Project_1\Apple-Stock-App\scaler.pkl", "rb"))
last_60 = np.load(r"C:\Users\krish\OneDrive\Desktop\ExcelR_Project_1\Apple-Stock-App\last_60.npy")

df = pd.read_csv(r"C:\Users\krish\OneDrive\Desktop\ExcelR_Project_1\AAPL.csv")
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df.set_index('Date', inplace=True)

# PAGE TITLE
st.title("Apple Stock Price Prediction")

# SIDEBAR
days = st.sidebar.slider("Select number of days", 1, 100, 30)
st.sidebar.markdown("---")
st.sidebar.info("Model Used: LSTM\n\nTime Series Forecasting")

# PAST DATA
st.subheader("Past Stock Prices")
st.line_chart(df['Close'])

# PREDICTION
st.subheader("Future Price Prediction")

if st.button("Predict"):

    future_predictions = []
    current_input = last_60.copy()

    for i in range(days):
        pred = model.predict(current_input.reshape(1,60,1))
        future_predictions.append(pred[0][0])
        current_input = np.vstack((current_input[1:], pred))

    future_predictions = scaler.inverse_transform(
        np.array(future_predictions).reshape(-1,1)
    )

    # Get last date from dataset
    last_date = df.index[-1]

    # Create future dates
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days
    )

    # Create dataframe with dates
    df_pred = pd.DataFrame({
        "Date": future_dates,
        "Predicted Price": future_predictions.flatten()
    })

    df_pred.set_index("Date", inplace=True)

    # METRICS 
    col1, col2, col3 = st.columns(3)

    col1.metric("Days Predicted", days)
    col2.metric("Max Price", f"${df_pred['Predicted Price'].max():.2f}")
    col3.metric("Min Price", f"${df_pred['Predicted Price'].min():.2f}")

    st.markdown("---")

    # RESULT CHART
    st.write(f"Prediction starts from: {future_dates[0].date()}")
    st.line_chart(df_pred)

    # TABLE
    st.dataframe(df_pred)
    st.success("Prediction Completed")