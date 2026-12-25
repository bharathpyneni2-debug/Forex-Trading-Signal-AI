import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Forex Trading Signal AI",
    page_icon="📈",
    layout="wide"
)

st.title("Forex Trading Signal AI Agent")
st.caption("EUR/USD Market Analysis | Technical Indicators | Risk Analytics")

# Load datasets
@st.cache_data
def load_data():
    forex = pd.read_csv(DATA_DIR / "forex_technical_indicators.csv")
    trades = pd.read_csv(DATA_DIR / "clean_trade_log.csv")
    monte_carlo = pd.read_csv(DATA_DIR / "monte_carlo_results.csv")
    backtest = pd.read_csv(DATA_DIR / "backtest_results.csv")
    comparison = pd.read_csv(REPORT_DIR / "model_comparison.csv")
    return forex, trades, monte_carlo, backtest, comparison

try:
    forex, trades, monte_carlo, backtest, comparison = load_data()
except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.stop()

# Sidebar
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Forex Analysis",
        "Trading Signals",
        "Model Performance",
        "Risk Analysis",
        "Backtesting"
    ]
)

# Overview
if section == "Overview":
    st.header("Project Overview")

    latest_price = forex.iloc[-1]["Close"]
    latest_signal = forex.iloc[-1]["Signal"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Latest EUR/USD Close", f"{latest_price:.5f}")
    col2.metric("Latest Trading Signal", str(latest_signal))
    col3.metric("Total Trade Records", len(trades))

    st.subheader("EUR/USD Closing Price")
    chart_data = forex.tail(150).copy()
    chart_data["DateTime"] = pd.to_datetime(chart_data["DateTime"])
    st.line_chart(chart_data.set_index("DateTime")["Close"])

    st.subheader("Project Modules")
    st.write("""
    - Data cleaning and exploratory analysis
    - Technical indicator calculation
    - Machine learning classification
    - Trading strategy backtesting
    - Monte Carlo risk analysis
    - Model comparison and evaluation
    """)

# Forex Analysis
elif section == "Forex Analysis":
    st.header("Forex Technical Analysis")

    chart_data = forex.tail(150).copy()
    chart_data["DateTime"] = pd.to_datetime(chart_data["DateTime"])
    chart_data = chart_data.set_index("DateTime")

    st.subheader("Closing Price and Moving Averages")
    st.line_chart(chart_data[["Close", "SMA_20", "SMA_50"]])

    st.subheader("RSI")
    st.line_chart(chart_data["RSI_14"])

    st.subheader("MACD")
    st.line_chart(chart_data[["MACD", "MACD_Signal"]])

    st.subheader("Recent Market Data")
    st.dataframe(forex.tail(20), use_container_width=True)

# Trading Signals
elif section == "Trading Signals":
    st.header("Trading Signals")

    st.subheader("Signal Distribution")
    signal_counts = forex["Signal"].value_counts()
    st.bar_chart(signal_counts)

    st.subheader("Latest Signals")
    st.dataframe(
        forex[["DateTime", "Close", "RSI_14", "MACD", "Signal"]].tail(30),
        use_container_width=True
    )

    st.warning(
        "These are rule-based research signals, not guaranteed trading recommendations."
    )

# Model Performance
elif section == "Model Performance":
    st.header("Machine Learning Model Performance")

    st.subheader("Model Comparison")
    st.dataframe(comparison, use_container_width=True)

    st.subheader("Model Accuracy Comparison")
    if "Model" in comparison.columns and "Accuracy" in comparison.columns:
        st.bar_chart(comparison.set_index("Model")["Accuracy"])

    st.subheader("Feature Importance")
    feature_image = REPORT_DIR / "feature_importance.png"

    if feature_image.exists():
        st.image(str(feature_image), use_container_width=True)

    confusion_image = REPORT_DIR / "confusion_matrix.png"

    st.subheader("Random Forest Confusion Matrix")
    if confusion_image.exists():
        st.image(str(confusion_image), use_container_width=True)

    st.info(
        "Model performance is experimental. Results do not establish a profitable trading strategy."
    )

# Risk Analysis
elif section == "Risk Analysis":
    st.header("Monte Carlo Risk Analysis")

    st.subheader("Monte Carlo Results")
    st.dataframe(monte_carlo.head(20), use_container_width=True)

    st.subheader("Monte Carlo Distribution")
    image_path = REPORT_DIR / "monte_carlo_distribution.png"

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)

    st.subheader("Monte Carlo Scenario Analysis")
    image_path = REPORT_DIR / "monte_carlo_scenarios.png"

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)

# Backtesting
elif section == "Backtesting":
    st.header("Trading Strategy Backtesting")

    st.metric(
        "Total Strategy Return",
        f"{backtest['Strategy_Return'].sum() * 100:.2f}%"
    )

    st.subheader("Backtest Results")
    st.line_chart(backtest.select_dtypes(include="number"))

    st.dataframe(backtest.tail(30), use_container_width=True)

    st.warning(
        "Historical backtesting excludes some real-world trading costs and does not guarantee future performance."
    )

st.divider()
st.caption("Forex Trading Signal AI Agent | Academic Project")