import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import BollingerBands

# Load data
df = pd.read_csv('merged_nifty50_clean.csv', parse_dates=['Date'])
df = df.sort_values(['Stock', 'Date'])

def add_features(stock_df):
    stock_df = stock_df.copy()
    # Basic returns for features
    stock_df['Return_1d'] = stock_df['Close'].pct_change()
    stock_df['Return_5d'] = stock_df['Close'].pct_change(5)
    stock_df['Return_20d'] = stock_df['Close'].pct_change(20)
    
    # Volatility
    stock_df['Volatility_5d'] = stock_df['Return_1d'].rolling(5).std()
    
    # RSI
    stock_df['RSI'] = RSIIndicator(close=stock_df['Close'], window=14).rsi()
    
    # MACD
    macd = MACD(close=stock_df['Close'])
    stock_df['MACD'] = macd.macd()
    
    # EMA ratio
    stock_df['EMA_10'] = EMAIndicator(close=stock_df['Close'], window=10).ema_indicator()
    stock_df['EMA_30'] = EMAIndicator(close=stock_df['Close'], window=30).ema_indicator()
    stock_df['EMA_ratio'] = stock_df['EMA_10'] / stock_df['EMA_30'] - 1
    
    # Volume change
    stock_df['Volume_change'] = stock_df['Volume'].pct_change()
    
    # Target: next day's closing price
    stock_df['Target_Price'] = stock_df['Close'].shift(-1)
    
    # Drop NaN
    stock_df = stock_df.dropna()
    return stock_df

print("Adding features...")
all_stocks = []
for stock in df['Stock'].unique()[:10]:  # Use first 10 stocks for speed (you can remove limit)
    stock_data = df[df['Stock'] == stock]
    stock_feat = add_features(stock_data)
    all_stocks.append(stock_feat)

model_df = pd.concat(all_stocks, ignore_index=True)
print(f"Total samples: {len(model_df)}")

# Features and target
feature_cols = ['Return_1d', 'Return_5d', 'Return_20d', 'Volatility_5d',
                'RSI', 'MACD', 'EMA_ratio', 'Volume_change']
X = model_df[feature_cols]
y = model_df['Target_Price']

# Train/test split by date
train_df = model_df[model_df['Date'] < '2018-01-01']
test_df = model_df[model_df['Date'] >= '2018-01-01']

X_train = train_df[feature_cols]
y_train = train_df['Target_Price']
X_test = test_df[feature_cols]
y_test = test_df['Target_Price']

print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

# Train Random Forest Regressor
print("Training Random Forest Regressor...")
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_reg.fit(X_train, y_train)

# Predict
y_pred = rf_reg.predict(X_test)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Also compute percentage RMSE (relative to average price)
avg_price = y_test.mean()
rmse_percent = (rmse / avg_price) * 100

print(f"\n--- Regression Results ---")
print(f"RMSE: {rmse:.2f} rupees")
print(f"RMSE (percent): {rmse_percent:.2f}%")
print(f"R² Score: {r2:.4f}")

# Optional: Show first 10 predictions vs actual
comparison = pd.DataFrame({'Actual': y_test.values[:10], 'Predicted': y_pred[:10]})
print("\nSample predictions vs actual:")
print(comparison)

# Save model
import joblib
joblib.dump(rf_reg, 'stock_price_regressor.pkl')
print("\nModel saved as stock_price_regressor.pkl")