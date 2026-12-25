Forex Trading Signal AI Agent

Project Overview

This project develops a data analytics and machine learning system to analyze Forex market data, generate trading signals, evaluate trading strategies, and assess financial risk.

Objectives

- Analyze historical Forex price data.
- Perform Exploratory Data Analysis (EDA).
- Calculate technical indicators.
- Generate BUY, SELL, and HOLD signals.
- Train and compare machine learning models.
- Evaluate model performance using classification metrics.
- Perform backtesting and Monte Carlo risk analysis.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- VS Code

Project Structure

Forex_Trading_Signal_AI/
│
├── data/
├── src/
├── notebooks/
├── models/
├── reports/
├── dashboards/
├── outputs/
└── README.md

Technical Indicators

- SMA 20
- SMA 50
- RSI 14
- MACD
- MACD Signal

Machine Learning Models

- Random Forest
- Logistic Regression
- Gradient Boosting

Model Evaluation

The models are compared using accuracy, precision, recall, and F1-score.

Logistic Regression achieved the best validation UP-class F1-score among the three tested models. Its final test accuracy was approximately 49.45%.

Risk Analysis

The project includes:

- Strategy backtesting
- Maximum drawdown
- Annualized volatility
- Sharpe ratio
- Monte Carlo simulation
- Value at Risk (VaR)
- Conditional Value at Risk (CVaR)

Results and Visualizations

The "reports/" folder contains:

- Forex price trend
- Moving averages
- RSI and MACD charts
- Trade PnL distribution
- Monte Carlo analysis
- Confusion matrix
- Feature importance
- Model comparison charts
- Final project summary

Important Disclaimer

This project is for educational and analytical purposes only. The model results do not establish that the strategy is profitable or suitable for live trading. Transaction costs, slippage, and further out-of-sample testing are necessary before real-world use.

How to Run

Install dependencies:

pip install pandas numpy matplotlib scikit-learn joblib

Run the Python scripts from the project root directory using:

python src/inspect_data.py

Run other scripts in the "src/" folder as required.