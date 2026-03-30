"""
Portfolio Optimizer - Day 4
Find optimal portfolios (max Sharpe, min volatility)
"""

import numpy as np
import pandas as pd
import json
from risk_engine import RiskEngine

def optimize_portfolios(returns, portfolios, risk_free_rate=0.02):
    """
    Evaluate all portfolios and find optimal ones
    
    Args:
        returns: DataFrame of returns
        portfolios: Array of portfolio weights
        risk_free_rate: Annual risk-free rate
        
    Returns:
        DataFrame with all portfolio metrics and optimal indices
    """
    print(f"Evaluating {len(portfolios)} portfolios...")
    
    # Initialize risk engine
    engine = RiskEngine(returns)
    
    # Calculate metrics for all portfolios
    results = []
    
    for i, weights in enumerate(portfolios):
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{len(portfolios)}...")
        
        metrics = engine.calculate_metrics(weights, risk_free_rate)
        metrics['portfolio_id'] = i
        results.append(metrics)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    print(f"✓ Evaluated all portfolios")
    
    return df, engine

def find_optimal_portfolios(df):
    """
    Find max Sharpe and min volatility portfolios
    
    Args:
        df: DataFrame with portfolio metrics
        
    Returns:
        Dictionary with optimal portfolio indices and metrics
    """
    # Max Sharpe
    max_sharpe_idx = df['sharpe'].idxmax()
    max_sharpe = df.loc[max_sharpe_idx]
    
    # Min Volatility
    min_vol_idx = df['volatility'].idxmin()
    min_vol = df.loc[min_vol_idx]
    
    optimal = {
        'max_sharpe': {
            'portfolio_id': int(max_sharpe['portfolio_id']),
            'return': float(max_sharpe['return']),
            'volatility': float(max_sharpe['volatility']),
            'sharpe': float(max_sharpe['sharpe']),
            'max_drawdown': float(max_sharpe['max_drawdown'])
        },
        'min_volatility': {
            'portfolio_id': int(min_vol['portfolio_id']),
            'return': float(min_vol['return']),
            'volatility': float(min_vol['volatility']),
            'sharpe': float(min_vol['sharpe']),
            'max_drawdown': float(min_vol['max_drawdown'])
        }
    }
    
    return optimal

def save_results(df, optimal, portfolios, assets):
    """
    Save optimization results
    """
    # Save all metrics
    df.to_csv("data/portfolio_metrics.csv", index=False)
    print(f"✓ Saved metrics for {len(df)} portfolios")
    
    # Save optimal portfolios
    optimal_weights = {
        'max_sharpe': {
            'weights': portfolios[optimal['max_sharpe']['portfolio_id']].tolist(),
            'allocation': {
                asset: float(weight) 
                for asset, weight in zip(assets, portfolios[optimal['max_sharpe']['portfolio_id']])
            },
            'metrics': optimal['max_sharpe']
        },
        'min_volatility': {
            'weights': portfolios[optimal['min_volatility']['portfolio_id']].tolist(),
            'allocation': {
                asset: float(weight) 
                for asset, weight in zip(assets, portfolios[optimal['min_volatility']['portfolio_id']])
            },
            'metrics': optimal['min_volatility']
        }
    }
    
    with open("data/optimal_portfolios.json", 'w') as f:
        json.dump(optimal_weights, f, indent=2)
    print(f"✓ Saved optimal portfolios")

def main():
    """
    Run portfolio optimization
    """
    print("=" * 50)
    print("DAY 4: PORTFOLIO OPTIMIZATION")
    print("=" * 50)
    
    # Load data
    print("\nLoading data...")
    returns = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
    portfolios = np.load("data/portfolios.npy")
    assets = returns.columns.tolist()
    
    # Optimize
    print("\nOptimizing portfolios...")
    df, engine = optimize_portfolios(returns, portfolios)
    
    # Find optimal
    print("\nFinding optimal portfolios...")
    optimal = find_optimal_portfolios(df)
    
    # Display results
    print("\n" + "=" * 50)
    print("🏆 OPTIMAL PORTFOLIOS")
    print("=" * 50)
    
    print("\n📈 MAX SHARPE RATIO:")
    print("-" * 50)
    max_sharpe_id = optimal['max_sharpe']['portfolio_id']
    print(f"Portfolio ID: {max_sharpe_id}")
    print(f"Return:       {optimal['max_sharpe']['return']*100:6.2f}%")
    print(f"Volatility:   {optimal['max_sharpe']['volatility']*100:6.2f}%")
    print(f"Sharpe:       {optimal['max_sharpe']['sharpe']:6.3f}")
    print(f"Max Drawdown: {optimal['max_sharpe']['max_drawdown']*100:6.2f}%")
    print("\nAllocation:")
    for asset, weight in zip(assets, portfolios[max_sharpe_id]):
        if weight > 0.01:
            print(f"  {asset:6s}: {weight*100:5.1f}%")
    
    print("\n📉 MIN VOLATILITY:")
    print("-" * 50)
    min_vol_id = optimal['min_volatility']['portfolio_id']
    print(f"Portfolio ID: {min_vol_id}")
    print(f"Return:       {optimal['min_volatility']['return']*100:6.2f}%")
    print(f"Volatility:   {optimal['min_volatility']['volatility']*100:6.2f}%")
    print(f"Sharpe:       {optimal['min_volatility']['sharpe']:6.3f}")
    print(f"Max Drawdown: {optimal['min_volatility']['max_drawdown']*100:6.2f}%")
    print("\nAllocation:")
    for asset, weight in zip(assets, portfolios[min_vol_id]):
        if weight > 0.01:
            print(f"  {asset:6s}: {weight*100:5.1f}%")
    
    # Save
    print("\n" + "-" * 50)
    save_results(df, optimal, portfolios, assets)
    
    print("\n" + "=" * 50)
    print("✓ DAY 4 COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    main()
