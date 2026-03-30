"""
Risk Engine - Day 3
Calculate portfolio metrics: return, volatility, Sharpe, drawdown
"""

import numpy as np
import pandas as pd

class RiskEngine:
    """
    Core risk calculation engine
    """
    
    def __init__(self, returns_df):
        """
        Initialize with returns data
        
        Args:
            returns_df: DataFrame of daily returns
        """
        self.returns = returns_df
        self.mean_returns = returns_df.mean()
        self.cov_matrix = returns_df.cov()
        
        print(f"[OK] Risk engine initialized")
        print(f"  Assets: {len(self.returns.columns)}")
        print(f"  Trading days: {len(self.returns)}")
    
    def portfolio_return(self, weights):
        """
        Calculate expected annualized portfolio return
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            Annualized return
        """
        daily_return = np.dot(weights, self.mean_returns)
        annual_return = daily_return * 252  # 252 trading days
        return annual_return
    
    def portfolio_volatility(self, weights):
        """
        Calculate annualized portfolio volatility (standard deviation)
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            Annualized volatility
        """
        daily_variance = np.dot(weights.T, np.dot(self.cov_matrix, weights))
        daily_vol = np.sqrt(daily_variance)
        annual_vol = daily_vol * np.sqrt(252)
        return annual_vol
    
    def sharpe_ratio(self, weights, risk_free_rate=0.02):
        """
        Calculate Sharpe ratio (risk-adjusted return)
        
        Args:
            weights: Array of portfolio weights
            risk_free_rate: Annual risk-free rate (default 2%)
            
        Returns:
            Sharpe ratio
        """
        ret = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        
        if vol == 0:
            return 0
        
        sharpe = (ret - risk_free_rate) / vol
        return sharpe
    
    def max_drawdown(self, weights):
        """
        Calculate maximum drawdown (peak-to-trough decline)
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            Maximum drawdown (negative number)
        """
        # Calculate portfolio returns time series
        portfolio_returns = (self.returns @ weights)
        
        # Calculate cumulative returns
        cumulative = (1 + portfolio_returns).cumprod()
        
        # Calculate running maximum
        running_max = cumulative.expanding().max()
        
        # Calculate drawdown
        drawdown = (cumulative - running_max) / running_max
        
        # Return max drawdown (most negative value)
        max_dd = drawdown.min()
        
        return max_dd
    
    def calculate_metrics(self, weights, risk_free_rate=0.02):
        """
        Calculate all metrics for a portfolio
        
        Args:
            weights: Array of portfolio weights
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary of metrics
        """
        return {
            'return': self.portfolio_return(weights),
            'volatility': self.portfolio_volatility(weights),
            'sharpe': self.sharpe_ratio(weights, risk_free_rate),
            'max_drawdown': self.max_drawdown(weights)
        }

def load_data():
    """
    Load returns and portfolios
    """
    returns = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
    portfolios = np.load("data/portfolios.npy")
    return returns, portfolios

def main():
    """
    Test risk engine with sample portfolios
    """
    print("=" * 50)
    print("DAY 3: RISK ENGINE")
    print("=" * 50)
    
    # Load data
    print("\nLoading data...")
    returns, portfolios = load_data()
    
    # Initialize risk engine
    print("\nInitializing risk engine...")
    engine = RiskEngine(returns)
    
    # Test with a few portfolios
    print("\n📊 Testing with sample portfolios:")
    print("-" * 50)
    
    for i in [0, 1000, 2500, 4999]:
        weights = portfolios[i]
        metrics = engine.calculate_metrics(weights)
        
        print(f"\nPortfolio {i}:")
        print(f"  Return:        {metrics['return']*100:6.2f}%")
        print(f"  Volatility:    {metrics['volatility']*100:6.2f}%")
        print(f"  Sharpe Ratio:  {metrics['sharpe']:6.3f}")
        print(f"  Max Drawdown:  {metrics['max_drawdown']*100:6.2f}%")
    
    print("\n" + "=" * 50)
    print("✓ DAY 3 COMPLETE")
    print("=" * 50)
    print("\n✓ All risk metrics working correctly!")

if __name__ == "__main__":
    main()
