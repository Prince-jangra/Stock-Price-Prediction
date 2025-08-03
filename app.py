import streamlit as st
import yfinance as yf
import numpy as np
import os
from datetime import date
import plotly.graph_objs as go

st.set_page_config(
    page_title="📈 SmartStock: AI Price Predictor",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown(
    """
    <style>
        .main {
            background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
            color: white;
        }
        .block-container {
            padding-top: 2rem;
        }
        .stTextInput, .stDateInput, .stButton {
            background-color: #ffffff10 !important;
            border-radius: 10px;
            padding: 10px;
        }
        .stButton>button {
            background-color: #00bcd4;
            color: white;
            border-radius: 8px;
            font-weight: bold;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📊 SmartStock: AI-Powered Stock Price Prediction")
st.markdown("Use historical stock data to predict the **next closing price** using a trained Machine Learning model.")

ticker = st.text_input("🔤 Stock Ticker Symbol", "AAPL")
start_date = st.date_input("📅 Start Date", date(2022, 1, 1))
end_date = st.date_input("📅 End Date", date.today())

model = None
try:
    import joblib
    model = joblib.load("my_model.pkl")
    st.success("✅ Model loaded successfully using joblib.")
except Exception as e1:
    try:
        import pickle
        with open("my_model.pkl", "rb") as f:
            model = pickle.load(f)
        st.success("✅ Model loaded successfully using pickle.")
    except Exception as e2:
        st.error(f"❌ Failed to load model.\n\n**Joblib error:** {e1}\n\n**Pickle error:** {e2}")
        st.stop()

if st.button("🚀 Predict Stock Price"):
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        if data.empty:
            st.warning("⚠️ No data found for this ticker and date range.")
        else:
            last_close = data['Close'].values[-1]
            input_features = np.array([[last_close]])
            predicted_price = model.predict(input_features)[0]
            st.success(f"📈 Predicted Next Close Price: **${predicted_price:.2f}**")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Closing Price'))
            fig.update_layout(
                title=f"{ticker.upper()} Historical Closing Prices",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                template="plotly_dark",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"❌ Error during prediction: {str(e)}")
