import pandas as pd
import numpy as np

df = pd.read_csv('merged_nifty50_clean.csv', parse_dates=['Date'])
df = df.sort_values(['Stock', 'Date'])
df['Return'] = df.groupby('Stock')['Close'].pct_change()
df_recent = df[df['Date'] >= '2015-01-01']

def max_drawdown(returns):
    cum = (1 + returns).cumprod()
    running_max = cum.expanding().max()
    dd = (cum - running_max) / running_max
    return dd.min()

def sortino_ratio(returns, rf=0.05, periods=252):
    excess = returns - rf/periods
    downside = excess[excess < 0]
    downside_dev = np.sqrt((downside**2).mean()) * np.sqrt(periods)
    avg_excess = excess.mean() * periods
    return avg_excess / downside_dev if downside_dev != 0 else np.nan

risk_stats = []
for stock in df_recent['Stock'].unique():
    rets = df_recent[df_recent['Stock'] == stock]['Return'].dropna()
    if len(rets) < 100:
        continue
    sharpe = (rets.mean()*252) / (rets.std()*np.sqrt(252)) if rets.std() > 0 else 0
    sortino = sortino_ratio(rets)
    mdd = max_drawdown(rets)
    vol = rets.std() * np.sqrt(252)
    risk_stats.append([stock, sharpe, sortino, mdd, vol])

risk_df = pd.DataFrame(risk_stats, columns=['Stock', 'Sharpe', 'Sortino', 'Max_Drawdown', 'Volatility'])
print("Top 10 least drawdown stocks:")
print(risk_df.head(10).round(4))

# Load portfolios
cons = pd.read_csv('conservative_portfolio.csv')
bal = pd.read_csv('balanced_portfolio.csv')
agg = pd.read_csv('aggressive_portfolio.csv')

def portfolio_metrics(port, risk):
    # Remove conflicting columns from portfolio (keep only Stock and Weight)
    port_clean = port[['Stock', 'Weight']].copy()
    merged = port_clean.merge(risk, on='Stock')
    w = merged['Weight'].values
    port_vol = np.sqrt((w**2 * merged['Volatility']**2).sum())
    port_dd = (w * merged['Max_Drawdown']).sum()
    port_sharpe = (w * merged['Sharpe']).sum()
    return port_vol, port_dd, port_sharpe

cons_v, cons_dd, cons_s = portfolio_metrics(cons, risk_df)
bal_v, bal_dd, bal_s = portfolio_metrics(bal, risk_df)
agg_v, agg_dd, agg_s = portfolio_metrics(agg, risk_df)

print("\n" + "="*50)
print("PORTFOLIO RISK ASSESSMENT")
print(f"Conservative - Volatility: {cons_v:.4f}, Drawdown: {cons_dd:.4f}, Sharpe: {cons_s:.4f}")
print(f"Balanced     - Volatility: {bal_v:.4f}, Drawdown: {bal_dd:.4f}, Sharpe: {bal_s:.4f}")
print(f"Aggressive   - Volatility: {agg_v:.4f}, Drawdown: {agg_dd:.4f}, Sharpe: {agg_s:.4f}")

risk_df.to_csv('stock_risk_metrics.csv', index=False)
print("\nSaved stock_risk_metrics.csv")