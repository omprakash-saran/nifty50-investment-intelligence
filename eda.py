import pandas as pd
import glob
import matplotlib.pyplot as plt

# Get all CSV files
all_files = glob.glob("*.csv")

# Filter: exclude NIFTY50_all, merged_nifty50, stock_metadata, and any file with 'metadata' or 'all'
stock_files = []
for f in all_files:
    name = f.replace('.csv', '')
    if name not in ['NIFTY50_all', 'merged_nifty50', 'stock_metadata'] and 'metadata' not in name.lower():
        stock_files.append(f)

print(f"Found {len(stock_files)} stock files")

df_list = []
for f in stock_files:
    name = f.replace('.csv', '')
    print(f"Loading {name}")
    temp = pd.read_csv(f, low_memory=False)
    # Keep only necessary columns (some files may have extra columns)
    if 'Close' in temp.columns:
        temp['Stock'] = name
        df_list.append(temp)

df = pd.concat(df_list, ignore_index=True)
print(f"Total rows: {df.shape[0]}")

# Keep only columns we need (rename if case differs)
keep_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
available_cols = [c for c in keep_cols if c in df.columns]
df = df[available_cols + ['Stock']]

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['Stock', 'Date'])
df = df.dropna(subset=['Close'])

print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
print(f"Rows after cleaning: {df.shape[0]}")

df.to_csv('merged_nifty50_clean.csv', index=False)
print("Saved merged_nifty50_clean.csv")

# Plot first stock
first = df['Stock'].iloc[0]
sample = df[df['Stock'] == first]
plt.figure(figsize=(12,5))
plt.plot(sample['Date'], sample['Close'])
plt.title(f'{first} Closing Price')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.grid(True)
plt.savefig('closing_price_plot.png', dpi=150)
print(f"Saved plot as closing_price_plot.png")

# Volatility (excluding any merged file)
df['Return'] = df.groupby('Stock')['Close'].pct_change()
vol = df.groupby('Stock')['Return'].std().dropna().sort_values(ascending=False)
print("\nTop 5 most volatile stocks:")
print(vol.head(5))