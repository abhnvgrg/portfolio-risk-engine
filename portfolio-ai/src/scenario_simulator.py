"""
Scenario Simulator - Day 5 (THE DIFFERENTIATOR)
Simulate portfolio performance under different market conditions
"""

import numpy as np
import pandas as pd
import json
from risk_engine import RiskEngine

class ScenarioSimulator:
    """
    Simulate different market scenarios
    """
    
    def __init__(self, returns_df):
        """
        Initialize with historical returns
        """
        self.base_returns = returns_df
        self.scenarios = {
            'normal': self._normal_market,
            'crash': self._market_crash,
            'bull': self._bull_market,
            'high_volatility': self._high_volatility,
            'stagflation': self._stagflation,
            'flash_crash': self._flash_crash
        }
    
    def _normal_market(self, returns):
        """Current market conditions (baseline)"""
        return returns
    
    def _market_crash(self, returns):
        """
        Market crash scenario: -30% equity drop, flight to safety
        """
        stressed = returns.copy()
        
        # Equities down significantly
        equity_assets = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'GOOGL']
        for asset in equity_assets:
            if asset in stressed.columns:
                stressed[asset] = stressed[asset] * 0.7 - 0.001  # 30% reduction + negative drift
        
        # Bonds benefit (flight to safety)
        safe_assets = ['TLT', 'BND']
        for asset in safe_assets:
            if asset in stressed.columns:
                stressed[asset] = stressed[asset] * 1.2 + 0.0005
        
        # Gold moderately benefits
        if 'GLD' in stressed.columns:
            stressed['GLD'] = stressed['GLD'] * 1.1 + 0.0003
        
        return stressed
    
    def _bull_market(self, returns):
        """
        Bull market: strong equity performance
        """
        stressed = returns.copy()
        
        # Equities rally
        equity_assets = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'GOOGL']
        for asset in equity_assets:
            if asset in stressed.columns:
                stressed[asset] = stressed[asset] * 1.3 + 0.0008
        
        # Bonds underperform
        safe_assets = ['TLT', 'BND']
        for asset in safe_assets:
            if asset in stressed.columns:
                stressed[asset] = stressed[asset] * 0.8 - 0.0002
        
        return stressed
    
    def _high_volatility(self, returns):
        """
        High volatility: increased uncertainty, wild swings
        """
        stressed = returns.copy()
        
        # Amplify all movements by 2x
        stressed = stressed * 2.0
        
        # Add random shocks
        np.random.seed(42)
        for col in stressed.columns:
            shock_mask = np.random.random(len(stressed)) < 0.05  # 5% of days
            shock_size = np.random.normal(0, 0.03, len(stressed))
            stressed.loc[shock_mask, col] += shock_size[shock_mask]
        
        return stressed
    
    def _stagflation(self, returns):
        """
        Stagflation: low growth, high inflation
        Everything suffers except gold
        """
        stressed = returns.copy()
        
        # All assets underperform
        for asset in stressed.columns:
            if asset != 'GLD':
                stressed[asset] = stressed[asset] * 0.6 - 0.0005
        
        # Gold benefits from inflation hedge
        if 'GLD' in stressed.columns:
            stressed['GLD'] = stressed['GLD'] * 1.4 + 0.001
        
        return stressed
    
    def _flash_crash(self, returns):
        """
        Flash crash: sudden 10% drop in equities, quick recovery
        """
        stressed = returns.copy()
        
        # Inject a single crash day
        crash_day = len(stressed) // 2
        equity_assets = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'GOOGL']
        
        for asset in equity_assets:
            if asset in stressed.columns:
                stressed.iloc[crash_day, stressed.columns.get_loc(asset)] = -0.10
        
        return stressed
    
    def simulate_scenario(self, scenario_name, weights):
        """
        Run a specific scenario and calculate metrics
        
        Args:
            scenario_name: Name of scenario to run
            weights: Portfolio weights
            
        Returns:
            Dictionary of metrics under scenario
        """
        if scenario_name not in self.scenarios:
            raise ValueError(f"Unknown scenario: {scenario_name}")
        
        # Apply scenario transformation
        scenario_returns = self.scenarios[scenario_name](self.base_returns)
        
        # Calculate metrics
        engine = RiskEngine(scenario_returns)
        metrics = engine.calculate_metrics(weights)
        
        return metrics
    
    def simulate_all(self, weights):
        """
        Run all scenarios for a portfolio
        
        Args:
            weights: Portfolio weights
            
        Returns:
            Dictionary with results for all scenarios
        """
        results = {}
        
        for scenario_name in self.scenarios.keys():
            results[scenario_name] = self.simulate_scenario(scenario_name, weights)
        
        return results

def load_optimal_portfolios():
    """
    Load optimal portfolios from Day 4
    """
    with open("data/optimal_portfolios.json", 'r') as f:
        optimal = json.load(f)
    return optimal

def main():
    """
    Run scenario analysis on optimal portfolios
    """
    print("=" * 50)
    print("DAY 5: SCENARIO SIMULATOR")
    print("=" * 50)
    
    # Load data
    print("\nLoading data...")
    returns = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
    optimal = load_optimal_portfolios()
    
    # Initialize simulator
    print("Initializing scenario simulator...")
    simulator = ScenarioSimulator(returns)
    print(f"✓ {len(simulator.scenarios)} scenarios ready")
    
    # Simulate for both optimal portfolios
    results = {}
    
    for portfolio_type in ['max_sharpe', 'min_volatility']:
        print(f"\n{'='*50}")
        print(f"📊 {portfolio_type.upper().replace('_', ' ')}")
        print(f"{'='*50}")
        
        weights = np.array(optimal[portfolio_type]['weights'])
        
        # Run all scenarios
        scenario_results = simulator.simulate_all(weights)
        results[portfolio_type] = scenario_results
        
        # Display results
        print(f"\n{'Scenario':<20} {'Return':<10} {'Volatility':<12} {'Sharpe':<10} {'Drawdown':<10}")
        print("-" * 70)
        
        for scenario_name, metrics in scenario_results.items():
            print(f"{scenario_name:<20} "
                  f"{metrics['return']*100:>8.2f}%  "
                  f"{metrics['volatility']*100:>10.2f}%  "
                  f"{metrics['sharpe']:>8.3f}  "
                  f"{metrics['max_drawdown']*100:>8.2f}%")
    
    # Save results
    print("\n" + "=" * 50)
    
    # Convert to JSON-serializable format
    output = {}
    for portfolio_type, scenario_results in results.items():
        output[portfolio_type] = {}
        for scenario_name, metrics in scenario_results.items():
            output[portfolio_type][scenario_name] = {
                'return': float(metrics['return']),
                'volatility': float(metrics['volatility']),
                'sharpe': float(metrics['sharpe']),
                'max_drawdown': float(metrics['max_drawdown'])
            }
    
    with open("data/scenario_results.json", 'w') as f:
        json.dump(output, f, indent=2)
    
    print("✓ Saved scenario results")
    
    print("\n" + "=" * 50)
    print("✓ DAY 5 COMPLETE")
    print("=" * 50)
    print("\n🔥 Scenario analysis complete!")
    print("   This is what separates you from 99% of candidates.")

if __name__ == "__main__":
    main()
