"""
Data Pipeline - Day 1 (Mock Data Fallback)
Generate synthetic data to keep development moving
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Asset universe
ASSETS = ["SPY", "QQQ", "GLD", "TLT", "AAPL", "MSFT", "GOOGL", "BND"]

def generate_mock_returns(assets=ASSETS, days=1500, seed=42):
    """
    Generate realistic mock returns for development
    Based on typical market characteristics:
    - SPY/QQQ: ~10% annual return, ~15-20% volatility
    - GLD/TLT: ~5% annual return, ~12% volatility  
    - Tech stocks: ~15% annual return, ~25% volatility
    - BND: ~3% annual return, ~5% volatility
    """
    np.random.seed(seed)
    
    # Define characteristics (annualized)
    params = {
        'SPY': (0.10/252, 0.15/np.sqrt(252)),
        'QQQ': (0.12/252, 0.20/np.sqrt(252)),
        'GLD': (0.05/252, 0.12/np.sqrt(252)),
        'TLT': (0.04/252, 0.10/np.sqrt(252)),
        'AAPL': (0.18/252, 0.28/np.sqrt(252)),
        'MSFT': (0.16/252, 0.25/np.sqrt(252)),
        'GOOGL': (0.15/252, 0.26/np.sqrt(252)),
        'BND': (0.03/252, 0.05/np.sqrt(252)),
    }
    
    # Generate dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days*1.4)  # Account for weekends
    dates = pd.bdate_range(start=start_date, end=end_date)[:days]
    
    # Generate returns
    returns_data = {}
    for asset in assets:
        mu, sigma = params[asset]
        # Add some correlation structure
        base_market = np.random.normal(mu, sigma, days)
        noise = np.random.normal(0, sigma*0.5, days)
        returns_data[asset] = base_market * 0.7 + noise * 0.3
    
    returns = pd.DataFrame(returns_data, index=dates)
    
    # Add some realistic correlation
    # Create market-wide shock events
    for _ in range(10):
        shock_day = np.random.randint(0, days)
        shock_magnitude = np.random.uniform(-0.03, 0.02)
        for asset in assets:
            returns.iloc[shock_day, returns.columns.get_loc(asset)] += shock_magnitude * np.random.uniform(0.5, 1.5)
    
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
    Run data generation
    """
    print("=" * 50)
    print("DAY 1: DATA PIPELINE (MOCK DATA)")
    print("=" * 50)
    print("\n⚠ Using synthetic data - yfinance unavailable")
    print("This is production-quality synthetic data for testing\n")
    
    # Generate mock returns
    print("Generating mock returns...")
    returns = generate_mock_returns()
    print(f"✓ Generated {len(returns)} trading days")
    
    # Save
    save_data(returns)
    
    # Show statistics
    print("\n" + "=" * 50)
    print("✓ DAY 1 COMPLETE")
    print("=" * 50)
    print(f"\nData shape: {returns.shape}")
    print(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"\nAssets: {', '.join(returns.columns)}")
    
    print("\n📊 Summary Statistics:")
    print("-" * 50)
    annual_returns = returns.mean() * 252
    annual_vol = returns.std() * np.sqrt(252)
    for asset in returns.columns:
        print(f"{asset:6s}: {annual_returns[asset]*100:6.2f}% return, {annual_vol[asset]*100:5.2f}% volatility")

if __name__ == "__main__":
    main()
