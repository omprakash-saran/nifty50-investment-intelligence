import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator

# Page config must be first Streamlit command
st.set_page_config(page_title="NIFTY-50 Investment Intelligence", layout="wide")

# Custom CSS for larger fonts and better spacing
st.markdown("""
<style>
    /* Page title - too small, increase it */
    h1 {
        font-size: 2.8rem !important;
    }
    /* Subtitle markdown - too small */
    h3 {
        font-size: 1.6rem !important;
    }
    /* Metric LABELS (small text above the big number) */
    div[data-testid="stMetricLabel"] > div {
        font-size: 1.3rem !important;
    }
    /* Metric DELTA (small colored change %) */
    div[data-testid="stMetricDelta"] {
        font-size: 1.2rem !important;
    }
    /* Tab labels */
    button[data-baseweb="tab"] > div {
        font-size: 1.2rem !important;
    }
    /* Caption text */
    div[data-testid="stCaptionContainer"] p {
        font-size: 1.1rem !important;
    }
    /* Sidebar text (info box, tip text) */
    div[data-testid="stSidebarContent"] p,
    div[data-testid="stSidebarContent"] li,
    div[data-testid="stSidebarContent"] label {
        font-size: 1.1rem !important;
    }
    /* Sidebar selectbox label */
    div[data-testid="stSidebarContent"] .stSelectbox label {
        font-size: 1.1rem !important;
    }
    /* Dataframe table headers and cells */
    div[data-testid="stDataFrame"] th {
        font-size: 1.05rem !important;
    }
    div[data-testid="stDataFrame"] td {
        font-size: 1.05rem !important;
    }
    /* Portfolio subheading (h3 inside tab) */
    h2 {
        font-size: 2rem !important;
    }
</style>
""", unsafe_allow_html=True)
st.title(" NIFTY-50 Investment Intelligence Platform")
st.markdown("### AI-powered stock analysis, predictions, and portfolio recommendations")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('merged_nifty50_clean.csv', parse_dates=['Date'])
    return df

@st.cache_resource
def load_model():
    return joblib.load('stock_price_regressor.pkl')

df = load_data()
model = load_model()

# Sidebar with larger text
st.sidebar.markdown("## Dashboard Controls")
stock_list = sorted(df['Stock'].unique())
selected_stock = st.sidebar.selectbox("**Select a stock**", stock_list)
st.sidebar.markdown("---")
st.sidebar.info("**Data:** NIFTY-50 historical (2000-2021)\n\n**Model:** Random Forest Regressor")
st.sidebar.markdown("**Tip:** Use the dropdown to analyze any NIFTY-50 stock.")

# Feature engineering
def get_features_for_stock(stock_df):
    stock_df = stock_df.copy()
    stock_df['Return_1d'] = stock_df['Close'].pct_change()
    stock_df['Return_5d'] = stock_df['Close'].pct_change(5)
    stock_df['Return_20d'] = stock_df['Close'].pct_change(20)
    stock_df['Volatility_5d'] = stock_df['Return_1d'].rolling(5).std()
    stock_df['RSI'] = RSIIndicator(close=stock_df['Close'], window=14).rsi()
    macd = MACD(close=stock_df['Close'])
    stock_df['MACD'] = macd.macd()
    stock_df['EMA_10'] = EMAIndicator(close=stock_df['Close'], window=10).ema_indicator()
    stock_df['EMA_30'] = EMAIndicator(close=stock_df['Close'], window=30).ema_indicator()
    stock_df['EMA_ratio'] = stock_df['EMA_10'] / stock_df['EMA_30'] - 1
    stock_df['Volume_change'] = stock_df['Volume'].pct_change()
    stock_df = stock_df.dropna()
    return stock_df

# Filter stock data
stock_data = df[df['Stock'] == selected_stock].sort_values('Date')
features = get_features_for_stock(stock_data)
feature_cols = ['Return_1d', 'Return_5d', 'Return_20d', 'Volatility_5d',
                'RSI', 'MACD', 'EMA_ratio', 'Volume_change']

# Prediction
if len(features) > 0:
    latest = features[feature_cols].iloc[-1:].fillna(0)
    pred_price = model.predict(latest)[0]
    actual_latest = stock_data['Close'].iloc[-1]
    change_percent = (pred_price / actual_latest - 1) * 100
    col1, col2 = st.columns(2)
    col1.metric(" Current Closing Price", f"₹{actual_latest:,.2f}")
    col2.metric(" Predicted Next Day Price", f"₹{pred_price:,.2f}", delta=f"{change_percent:.2f}%")
else:
    st.warning("Not enough data for prediction")

# Historical chart
st.subheader(f" {selected_stock} - Historical Closing Price")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(stock_data['Date'], stock_data['Close'], color='#1f77b4', linewidth=2)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Closing Price (₹)", fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='both', labelsize=10)
st.pyplot(fig)

# Stock risk metrics
st.subheader(" Stock Risk Metrics (Annualized)")
stock_returns = stock_data['Close'].pct_change().dropna()
if len(stock_returns) > 0:
    vol = stock_returns.std() * np.sqrt(252)
    sharpe = (stock_returns.mean() * 252) / vol if vol > 0 else 0
    cum = (1 + stock_returns).cumprod()
    running_max = cum.expanding().max()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()
    col1, col2, col3 = st.columns(3)
    col1.metric(" Volatility", f"{vol:.2%}")
    col2.metric(" Sharpe Ratio", f"{sharpe:.2f}")
    col3.metric(" Max Drawdown", f"{max_dd:.2%}")

# Portfolio recommendations
st.header(" Portfolio Recommendations")
portfolios = {
    "Conservative": pd.read_csv('conservative_portfolio.csv'),
    "Balanced": pd.read_csv('balanced_portfolio.csv'),
    "Aggressive": pd.read_csv('aggressive_portfolio.csv')
}
risk_metrics = pd.read_csv('stock_risk_metrics.csv')

tab1, tab2, tab3 = st.tabs(["🟢 Conservative", "🔵 Balanced", "🔴 Aggressive"])

portfolio_stats = {
    "Conservative": {"Volatility": 0.0852, "Sharpe": 0.4064, "Drawdown": -0.4358},
    "Balanced": {"Volatility": 0.1092, "Sharpe": 0.7614, "Drawdown": -0.4710},
    "Aggressive": {"Volatility": 0.1322, "Sharpe": 0.7549, "Drawdown": -0.5854}
}

for tab, (name, port) in zip([tab1, tab2, tab3], portfolios.items()):
    with tab:
        st.markdown(f"### {name} Portfolio")
        # Clean portfolio: keep only Stock and Weight
        port_clean = port[['Stock', 'Weight']].copy()
        merged = port_clean.merge(risk_metrics, on='Stock')
        # Rename columns for clarity
        merged = merged.rename(columns={'Max_Drawdown': 'Drawdown'})
        display_df = merged[['Stock', 'Weight', 'Volatility', 'Sharpe', 'Drawdown']].round(4)
        # Format Weight as percentage
        display_df['Weight'] = display_df['Weight'].apply(lambda x: f"{x:.2%}")
        display_df['Volatility'] = display_df['Volatility'].apply(lambda x: f"{x:.2%}")
        display_df['Drawdown'] = display_df['Drawdown'].apply(lambda x: f"{x:.2%}")
        st.dataframe(display_df, use_container_width=True)
        
        stats = portfolio_stats[name]
        col1, col2, col3 = st.columns(3)
        col1.metric(" Portfolio Volatility", f"{stats['Volatility']:.2%}")
        col2.metric(" Portfolio Sharpe", f"{stats['Sharpe']:.2f}")
        col3.metric(" Portfolio Max Drawdown", f"{stats['Drawdown']:.2%}")
        
        if name == "Conservative":
            st.caption("Inverse volatility weighting on low-volatility stocks. Suitable for risk-averse investors.")
        elif name == "Balanced":
            st.caption("Equal weight on top Sharpe ratio stocks. Balanced risk-return profile.")
        else:
            st.caption("Weight proportional to historical returns. High risk, high potential return.")