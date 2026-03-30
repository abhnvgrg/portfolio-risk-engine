"""
Data Pipeline - Day 1
Fetch historical data and compute returns
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

# Asset universe
ASSETS = ["SPY", "QQQ", "GLD", "TLT", "AAPL", "MSFT", "GOOGL", "BND"]

def fetch_data(assets=ASSETS, start_date="2019-01-01"):
    """
    Fetch historical adjusted close prices
    """
    print(f"Fetching data for {len(assets)} assets from {start_date}...")
    
    # Download one by one for reliability
    adj_close = {}
    for ticker in assets:
        try:
            print(f"  Downloading {ticker}...", end=" ")
            ticker_data = yf.download(ticker, start=start_date, progress=False)
            if not ticker_data.empty and 'Adj Close' in ticker_data.columns:
                adj_close[ticker] = ticker_data['Adj Close']
                print(f"✓ {len(ticker_data)} days")
            else:
                print(f"✗ No data")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    data = pd.DataFrame(adj_close)
    print(f"\n✓ Total: {len(data)} trading days for {data.shape[1]} assets")
    return data

def compute_returns(data):
    """
    Compute daily percentage returns
    """
    print("Computing returns...")
    returns = data.pct_change().dropna()
    print(f"✓ Computed {len(returns)} days of returns")
    return returns

def save_data(returns, filepath="data/returns.csv"):
    """
    Save processed returns to CSV
    """
    print(f"Saving to {filepath}...")
    returns.to_csv(filepath)
    print(f"✓ Saved {returns.shape[0]} rows × {returns.shape[1]} assets")

def main():
    """
    Run complete data pipeline
    """
    print("=" * 50)
    print("DAY 1: DATA PIPELINE")
    print("=" * 50)
    
    # Fetch data
    data = fetch_data()
    
    # Compute returns
    returns = compute_returns(data)
    
    # Save
    save_data(returns)
    
    print("\n" + "=" * 50)
    print("✓ DAY 1 COMPLETE")
    print("=" * 50)
    print(f"\nData shape: {returns.shape}")
    if len(returns) > 0:
        print(f"Date range: {returns.index[0]} to {returns.index[-1]}")
        print(f"\nAssets: {', '.join(returns.columns)}")
    else:
        print("⚠ No data available")

if __name__ == "__main__":
    main()
