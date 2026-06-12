# NIFTY-50 Investment Intelligence Platform

AI-powered stock analysis, price prediction, portfolio recommendations, and risk assessment for NIFTY-50 stocks (2000-2021).

## Features

- **Stock Price Predictor** – Random Forest Regressor predicts next day's closing price (RMSE: ₹804.82, R²: 0.865)
- **Interactive Dashboard** – Streamlit web app with stock selection, predictions, charts, and risk metrics
- **Portfolio Construction** – Three investment portfolios (Conservative, Balanced, Aggressive) with clear weighting strategies
- **Risk Assessment** – Volatility, Sharpe ratio, Sortino ratio, and maximum drawdown for stocks and portfolios

## Dataset

- Source: [Kaggle NIFTY-50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)
- 50 stocks, 21+ years (2000-2021), daily OHLCV data
- Cleaned dataset: `merged_nifty50_clean.csv` (235,192 rows)

## Project Structure
├── dashboard.py                 
├── predictor_regression.py      
├── portfolio.py                 
├── risk_assessment.py           
├── eda.py                       
├── test.py                      
├── merged_nifty50_clean.csv    
├── conservative_portfolio.csv   
├── balanced_portfolio.csv       
├── aggressive_portfolio.csv     
├── stock_risk_metrics.csv       
├── closing_price_plot.png       
├── requirements.txt             
└── README.md                 

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/omprakash-saran/nifty50-investment-intelligence.git
cd nifty50-investment-intelligence
```

### 2. Create virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** The large mod

### 3. Run the dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`.
