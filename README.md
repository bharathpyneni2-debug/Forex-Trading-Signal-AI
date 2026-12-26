Forex Trading Signal AI Agent

1. Project Overview

The Forex Trading Signal AI Agent is a data analytics and machine learning project designed to analyze foreign exchange market data, generate BUY, SELL, and HOLD signals, compare predictive models, and evaluate trading performance and financial risk.

The project combines technical indicators, machine learning, reinforcement learning, backtesting, Monte Carlo simulation, and interactive dashboards.

2. Project Objectives

- Analyze and clean historical Forex datasets.
- Perform Exploratory Data Analysis (EDA).
- Calculate technical indicators.
- Generate BUY, SELL, and HOLD trading signals.
- Develop and compare machine learning models.
- Implement a Q-learning reinforcement learning agent.
- Build an ensemble prediction model.
- Perform walk-forward validation.
- Evaluate trading performance and financial risk.
- Develop interactive dashboards using Streamlit and Power BI.

3. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Power BI
- DAX
- Visual Studio Code

4. Project Structure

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

5. Data Processing and EDA

The project uses three datasets:

- Forex price data
- Trade log data
- Monte Carlo scenarios

Data cleaning, validation, missing-value checks, and exploratory analysis were performed.

The historical price dataset contains 500 EUR/USD records.

6. Technical Indicators

The following indicators were calculated:

- Simple Moving Average (SMA 20)
- Simple Moving Average (SMA 50)
- Relative Strength Index (RSI 14)
- Moving Average Convergence Divergence (MACD)
- MACD Signal

Trading signals are generated using indicator-based rules.

7. Machine Learning Models

The following models were implemented:

- Random Forest
- Logistic Regression
- Gradient Boosting
- XGBoost
- Random Forest and XGBoost Ensemble

Models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

A separate Random Forest experiment achieved approximately 53.85% test accuracy. Results across experiments varied, and predictive performance remains limited.

8. Reinforcement Learning

A Q-learning agent was implemented to evaluate BUY, HOLD, and SELL actions.

The implementation includes:

- State representation
- Reward calculation
- Episode-based training
- Cumulative reward evaluation

9. Backtesting and Risk Analysis

The project includes:

- Trading strategy backtesting
- Maximum drawdown
- Annualized volatility
- Sharpe ratio
- Active-period win rate
- Monte Carlo simulation
- Value at Risk (VaR)
- Conditional Value at Risk (CVaR)
- Currency-pair performance analysis
- Walk-forward validation

Walk-forward validation achieved approximately 50.21% average accuracy across five test folds.

10. Dashboards

Streamlit Dashboard

An interactive dashboard was developed with:

- Overview
- Forex Analysis
- Trading Signals
- Model Performance
- Risk Analysis
- Backtesting

Run using:

python -m streamlit run dashboards/app.py

Power BI Dashboard

A Power BI dashboard was created with DAX measures and visualizations covering:

- Total Forex Records
- BUY, SELL, and HOLD signals
- Total Trades
- Winning and Losing Trades
- Win Rate
- Total and Average PnL
- Profit Factor
- Monte Carlo performance
- Currency-pair PnL comparison
- Forex closing-price trend
- Trading signal distribution
- Trade performance table

Power BI report: "Bharath_PowerBI.pbix"

11. Results and Visualizations

The reports folder includes:

- Forex price trend
- Moving averages
- RSI and MACD charts
- Trade PnL distribution
- Feature importance
- Model comparison charts
- Confusion matrices
- Monte Carlo distribution
- Reinforcement learning rewards
- Walk-forward accuracy
- Currency-pair risk charts

12. Important Limitations

- Historical price data is available only for EUR/USD.
- Other currency-pair comparisons use the supplied trade log, not complete historical price series.
- Model predictive performance is relatively weak.
- Backtesting uses simplified assumptions and does not fully account for transaction costs and slippage.
- Further out-of-sample testing is required before any real-world trading application.

13. Disclaimer

This project is intended for educational and analytical purposes only. Its predictions and trading signals should not be treated as financial advice or guarantees of profitability.

14. Author

Bharath Naidu