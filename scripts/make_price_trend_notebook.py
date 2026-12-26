import os
import nbformat as nbf

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE)

code_import = """import pandas as pd
import matplotlib.pyplot as plt
from ipywidgets import interact, Dropdown, DatePicker

df = pd.read_parquet('../data/parquet/dse_ohlcv.parquet')
df['date'] = pd.to_datetime(df['date'])
symbols = sorted(df['symbol'].unique())
print('Loaded', len(df), 'rows,', len(symbols), 'symbols')
"""

code_plot = """def plot_trend(symbol, start, end):
    sub = df[(df['symbol'] == symbol) & (df['date'] >= pd.Timestamp(start)) & (df['date'] <= pd.Timestamp(end))].sort_values('date')
    if sub.empty:
        print('No data for this selection.')
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sub['date'], sub['close'], label='Close', color='blue', linewidth=1.5)
    ax.fill_between(sub['date'], sub['low'], sub['high'], alpha=0.15, color='gray', label='High-Low range')
    ax.set_title(f'Price Trend: {symbol}')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price (BDT)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

interact(
    plot_trend,
    symbol=Dropdown(options=symbols, value=symbols[0], description='Ticker:'),
    start=DatePicker(value=pd.Timestamp('2020-01-01').date(), description='Start:'),
    end=DatePicker(value=pd.Timestamp('2026-12-24').date(), description='End:')
)
"""

nb = nbf.v4.new_notebook()
nb.cells.append(nbf.v4.new_code_cell(code_import))
nb.cells.append(nbf.v4.new_code_cell(code_plot))

os.makedirs('notebooks', exist_ok=True)
with open('notebooks/price_trend.ipynb', 'w') as f:
    nbf.write(nb, f)
print('Notebook written to notebooks/price_trend.ipynb')
