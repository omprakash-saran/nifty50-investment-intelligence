import pandas as pd
import numpy as np

# Load the cleaned merged data
df = pd.read_csv('merged_nifty50_clean.csv', parse_dates=['Date'])
df = df.sort_values(['Stock', 'Date'])

# Calculate daily returns for each stock
df['Return'] = df.groupby('Stock')['Close'].pct_change()

# Keep only 2015-2021 data for more recent performance
df_recent = df[df['Date'] >= '2015-01-01']

# Compute metrics per stock
stats = []
for stock in df_recent['Stock'].unique():
    stock_data = df_recent[df_recent['Stock'] == stock]
    if len(stock_data) < 100:
        continue
    avg_return = stock_data['Return'].mean() * 252  # annualized return (252 trading days)
    volatility = stock_data['Return'].std() * np.sqrt(252)  # annualized volatility
    sharpe = avg_return / volatility if volatility > 0 else 0
    stats.append({
        'Stock': stock,
        'Avg_Return': avg_return,
        'Volatility': volatility,
        'Sharpe': sharpe
    })

stats_df = pd.DataFrame(stats).sort_values('Volatility')
print("Top 10 low-volatility stocks (Conservative candidates):")
print(stats_df.head(10)[['Stock', 'Volatility', 'Avg_Return', 'Sharpe']])

# Portfolio construction functions
def conservative_portfolio(stats_df, n=10):
    # Select n stocks with lowest volatility
    low_vol = stats_df.nsmallest(n, 'Volatility').copy()
    # Inverse volatility weighting
    weights = 1 / low_vol['Volatility']
    weights = weights / weights.sum()
    low_vol['Weight'] = weights
    return low_vol[['Stock', 'Volatility', 'Avg_Return', 'Weight']]

def balanced_portfolio(stats_df, n=10):
    # Select top n stocks by Sharpe ratio
    high_sharpe = stats_df.nlargest(n, 'Sharpe').copy()
    # Equal weight
    high_sharpe['Weight'] = 1 / n
    return high_sharpe[['Stock', 'Sharpe', 'Avg_Return', 'Volatility', 'Weight']]

def aggressive_portfolio(stats_df, n=10):
    # Select top n stocks by average return
    high_return = stats_df.nlargest(n, 'Avg_Return').copy()
    # Weight proportional to return
    weights = high_return['Avg_Return'] / high_return['Avg_Return'].sum()
    high_return['Weight'] = weights
    return high_return[['Stock', 'Avg_Return', 'Volatility', 'Weight']]

# Generate portfolios
cons = conservative_portfolio(stats_df)
bal = balanced_portfolio(stats_df)
agg = aggressive_portfolio(stats_df)

print("\n" + "="*50)
print("CONSERVATIVE PORTFOLIO (Inverse Volatility Weighting)")
print(cons.round(4))
print(f"Portfolio expected annual return: {(cons['Weight'] * cons['Avg_Return']).sum():.4f}")
print(f"Portfolio expected volatility: {np.sqrt((cons['Weight']**2 * cons['Volatility']**2).sum()):.4f}")

print("\n" + "="*50)
print("BALANCED PORTFOLIO (Top 10 Sharpe, Equal Weight)")
print(bal.round(4))
print(f"Portfolio expected annual return: {(bal['Weight'] * bal['Avg_Return']).sum():.4f}")
print(f"Portfolio expected volatility: {np.sqrt((bal['Weight']**2 * bal['Volatility']**2).sum()):.4f}")

print("\n" + "="*50)
print("AGGRESSIVE PORTFOLIO (Proportional to Return)")
print(agg.round(4))
print(f"Portfolio expected annual return: {(agg['Weight'] * agg['Avg_Return']).sum():.4f}")
print(f"Portfolio expected volatility: {np.sqrt((agg['Weight']**2 * agg['Volatility']**2).sum()):.4f}")

# Save portfolios to CSV for later dashboard use
cons.to_csv('conservative_portfolio.csv', index=False)
bal.to_csv('balanced_portfolio.csv', index=False)
agg.to_csv('aggressive_portfolio.csv', index=False)
print("\nPortfolios saved as CSV files.")