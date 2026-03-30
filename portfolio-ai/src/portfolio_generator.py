"""
Portfolio Generator - Day 2
Generate random portfolio allocations
"""

import numpy as np
import pandas as pd
import json

def generate_random_weights(n_assets, n_portfolios=5000, seed=42):
    """
    Generate random portfolio weights using Dirichlet distribution
    Ensures weights sum to 1 and are non-negative
    """
    np.random.seed(seed)
    
    portfolios = []
    for i in range(n_portfolios):
        # Dirichlet generates nice weight distributions
        weights = np.random.dirichlet(np.ones(n_assets))
        portfolios.append(weights)
    
    return np.array(portfolios)

def save_portfolios(portfolios, assets, filepath="data/portfolios.npy", metadata_path="data/portfolios_meta.json"):
    """
    Save portfolio weights as numpy array and metadata as JSON
    """
    # Save weights
    np.save(filepath, portfolios)
    print(f"✓ Saved {len(portfolios)} portfolios to {filepath}")
    
    # Save metadata
    metadata = {
        'n_portfolios': len(portfolios),
        'n_assets': len(assets),
        'assets': list(assets),
        'shape': list(portfolios.shape)
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Saved metadata to {metadata_path}")

def load_returns(filepath="data/returns.csv"):
    """
    Load returns data
    """
    returns = pd.read_csv(filepath, index_col=0, parse_dates=True)
    return returns

def main():
    """
    Run portfolio generation
    """
    print("=" * 50)
    print("DAY 2: PORTFOLIO GENERATOR")
    print("=" * 50)
    
    # Load returns to get asset list
    print("\nLoading returns data...")
    returns = load_returns()
    assets = returns.columns
    n_assets = len(assets)
    print(f"✓ Loaded {n_assets} assets: {', '.join(assets)}")
    
    # Generate portfolios
    print(f"\nGenerating 5000 random portfolios...")
    portfolios = generate_random_weights(n_assets, n_portfolios=5000)
    print(f"✓ Generated {len(portfolios)} portfolios")
    
    # Show examples
    print("\n📊 Sample portfolios:")
    print("-" * 50)
    for i in [0, 1000, 2500, 4999]:
        weights = portfolios[i]
        print(f"\nPortfolio {i}:")
        for asset, weight in zip(assets, weights):
            if weight > 0.01:  # Only show significant weights
                print(f"  {asset:6s}: {weight*100:5.1f}%")
    
    # Save
    print("\n" + "-" * 50)
    save_portfolios(portfolios, assets)
    
    print("\n" + "=" * 50)
    print("✓ DAY 2 COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    main()
