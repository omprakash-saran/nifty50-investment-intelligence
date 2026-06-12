import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import BollingerBands

# Load data
df = pd.read_csv('merged_nifty50_clean.csv', parse_dates=['Date'])
df = df.sort_values(['Stock', 'Date'])

def add_indicators(stock_df):
    stock_df = stock_df.copy()
    # Basic returns
    stock_df['Return_1d'] = stock_df['Close'].pct_change()
    stock_df['Return_2d'] = stock_df['Close'].pct_change(2)
    stock_df['Return_5d'] = stock_df['Close'].pct_change(5)
    stock_df['Return_20d'] = stock_df['Close'].pct_change(20)
    
    # Volatility (rolling std of returns)
    stock_df['Volatility_5d'] = stock_df['Return_1d'].rolling(5).std()
    stock_df['Volatility_20d'] = stock_df['Return_1d'].rolling(20).std()
    
    # RSI (14 days)
    stock_df['RSI'] = RSIIndicator(close=stock_df['Close'], window=14).rsi()
    
    # MACD
    macd = MACD(close=stock_df['Close'])
    stock_df['MACD'] = macd.macd()
    stock_df['MACD_signal'] = macd.macd_signal()
    
    # EMA 10 and 30
    stock_df['EMA_10'] = EMAIndicator(close=stock_df['Close'], window=10).ema_indicator()
    stock_df['EMA_30'] = EMAIndicator(close=stock_df['Close'], window=30).ema_indicator()
    stock_df['EMA_ratio'] = stock_df['EMA_10'] / stock_df['EMA_30'] - 1
    
    # Bollinger Band position
    bb = BollingerBands(close=stock_df['Close'], window=20, window_dev=2)
    stock_df['BB_position'] = (stock_df['Close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband())
    
    # Volume change
    stock_df['Volume_change'] = stock_df['Volume'].pct_change()
    
    # Target: next day's direction (1 if up, 0 if down)
    stock_df['Target'] = (stock_df['Close'].shift(-1) > stock_df['Close']).astype(int)
    
    # Drop NaN rows
    stock_df = stock_df.dropna()
    return stock_df

# Apply to each stock
print("Adding technical indicators...")
all_stocks = []
for stock in df['Stock'].unique():
    stock_data = df[df['Stock'] == stock]
    stock_feat = add_indicators(stock_data)
    all_stocks.append(stock_feat)

model_df = pd.concat(all_stocks, ignore_index=True)
print(f"Shape: {model_df.shape}")

# Feature columns
feature_cols = ['Return_1d', 'Return_2d', 'Return_5d', 'Return_20d',
                'Volatility_5d', 'Volatility_20d', 'RSI', 'MACD', 'MACD_signal',
                'EMA_ratio', 'BB_position', 'Volume_change']

X = model_df[feature_cols]
y = model_df['Target']

# Train/test split by date
train_df = model_df[model_df['Date'] < '2018-01-01']
test_df = model_df[model_df['Date'] >= '2018-01-01']

X_train = train_df[feature_cols]
y_train = train_df['Target']
X_test = test_df[feature_cols]
y_test = test_df['Target']

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Random Forest
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {acc_rf:.4f}")

# Logistic Regression (simpler, often better for noisy data)
print("\nTraining Logistic Regression...")
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
print(f"Logistic Regression Accuracy: {acc_lr:.4f}")

# Use the better model
if acc_lr > acc_rf:
    best_model = lr
    best_acc = acc_lr
    print("\nUsing Logistic Regression as final model")
else:
    best_model = rf
    best_acc = acc_rf
    print("\nUsing Random Forest as final model")

print(f"Best accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
print("\nClassification Report (Best Model):")
print(classification_report(y_test, y_pred_lr if best_model is lr else y_pred_rf,
                            target_names=['Down', 'Up']))

# Feature importance (only for Random Forest)
if best_model is rf:
    importance = pd.DataFrame({'Feature': feature_cols, 'Importance': rf.feature_importances_})
    print("\nTop 5 features:")
    print(importance.sort_values('Importance', ascending=False).head(5))

# Save model
import joblib
joblib.dump(best_model, 'stock_predictor_best.pkl')
print("\nModel saved as stock_predictor_best.pkl")