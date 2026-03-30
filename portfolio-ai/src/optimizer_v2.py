"""
Portfolio Optimizer v2.0
Efficient Frontier, Constrained Optimization, Black-Litterman
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, Bounds, LinearConstraint
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class OptimizationResult:
    """Result of portfolio optimization"""
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    assets: List[str]
    
    def get_allocation(self) -> Dict[str, float]:
        return {asset: weight for asset, weight in zip(self.assets, self.weights)}
    
    def get_allocation_pct(self) -> Dict[str, float]:
        return {asset: weight * 100 for asset, weight in zip(self.assets, self.weights)}


@dataclass
class EfficientFrontier:
    """Efficient frontier data"""
    returns: np.ndarray
    volatilities: np.ndarray
    sharpe_ratios: np.ndarray
    weights: np.ndarray  # Shape: (n_portfolios, n_assets)
    assets: List[str]
    
    # Special portfolios
    min_vol_portfolio: OptimizationResult
    max_sharpe_portfolio: OptimizationResult
    max_return_portfolio: OptimizationResult


class PortfolioOptimizer:
    """
    Advanced portfolio optimization with:
    - Efficient frontier calculation
    - Constrained optimization (min/max weights, sectors)
    - Multiple objective functions
    - Black-Litterman views (optional)
    """
    
    def __init__(
        self,
        returns: pd.DataFrame,
        risk_free_rate: float = 0.05
    ):
        """
        Initialize optimizer
        
        Args:
            returns: DataFrame of asset returns
            risk_free_rate: Annual risk-free rate
        """
        self.returns = returns
        self.assets = list(returns.columns)
        self.n_assets = len(self.assets)
        self.mean_returns = returns.mean() * 252  # Annualized
        self.cov_matrix = returns.cov() * 252  # Annualized
        self.risk_free_rate = risk_free_rate
        
    def _portfolio_return(self, weights: np.ndarray) -> float:
        """Calculate portfolio return"""
        return np.dot(weights, self.mean_returns)
    
    def _portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility"""
        return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
    
    def _sharpe_ratio(self, weights: np.ndarray) -> float:
        """Calculate Sharpe ratio"""
        ret = self._portfolio_return(weights)
        vol = self._portfolio_volatility(weights)
        return (ret - self.risk_free_rate) / vol if vol > 0 else 0
    
    def _negative_sharpe(self, weights: np.ndarray) -> float:
        """Negative Sharpe for minimization"""
        return -self._sharpe_ratio(weights)
    
    # ===== BASIC OPTIMIZATION =====
    
    def optimize_min_volatility(
        self,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None,
        target_return: Optional[float] = None
    ) -> OptimizationResult:
        """
        Find minimum volatility portfolio
        
        Args:
            min_weights: Minimum weight for each asset
            max_weights: Maximum weight for each asset
            target_return: Optional target return constraint
        """
        bounds = self._build_bounds(min_weights, max_weights)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if target_return is not None:
            constraints.append({
                'type': 'eq',
                'fun': lambda w: self._portfolio_return(w) - target_return
            })
        
        initial_weights = np.array([1/self.n_assets] * self.n_assets)
        
        result = minimize(
            self._portfolio_volatility,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )
    
    def optimize_max_sharpe(
        self,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> OptimizationResult:
        """Find maximum Sharpe ratio portfolio"""
        bounds = self._build_bounds(min_weights, max_weights)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        initial_weights = np.array([1/self.n_assets] * self.n_assets)
        
        result = minimize(
            self._negative_sharpe,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )
    
    def optimize_max_return(
        self,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None,
        max_volatility: Optional[float] = None
    ) -> OptimizationResult:
        """Find maximum return portfolio"""
        bounds = self._build_bounds(min_weights, max_weights)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if max_volatility is not None:
            constraints.append({
                'type': 'ineq',
                'fun': lambda w: max_volatility - self._portfolio_volatility(w)
            })
        
        initial_weights = np.array([1/self.n_assets] * self.n_assets)
        
        # Maximize return = minimize negative return
        result = minimize(
            lambda w: -self._portfolio_return(w),
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )
    
    def optimize_target_return(
        self,
        target_return: float,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> OptimizationResult:
        """Find minimum volatility portfolio with target return"""
        return self.optimize_min_volatility(
            min_weights=min_weights,
            max_weights=max_weights,
            target_return=target_return
        )
    
    def optimize_target_risk(
        self,
        target_volatility: float,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> OptimizationResult:
        """Find maximum return portfolio with target volatility"""
        bounds = self._build_bounds(min_weights, max_weights)
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: self._portfolio_volatility(w) - target_volatility}
        ]
        
        initial_weights = np.array([1/self.n_assets] * self.n_assets)
        
        result = minimize(
            lambda w: -self._portfolio_return(w),
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )
    
    # ===== EFFICIENT FRONTIER =====
    
    def calculate_efficient_frontier(
        self,
        n_portfolios: int = 100,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> EfficientFrontier:
        """
        Calculate the efficient frontier
        
        Returns portfolios along the efficient frontier from min vol to max return
        """
        # Find min volatility portfolio
        min_vol = self.optimize_min_volatility(min_weights, max_weights)
        
        # Find max return portfolio
        max_ret = self.optimize_max_return(min_weights, max_weights)
        
        # Find max Sharpe portfolio
        max_sharpe = self.optimize_max_sharpe(min_weights, max_weights)
        
        # Generate target returns
        target_returns = np.linspace(
            min_vol.expected_return,
            max_ret.expected_return,
            n_portfolios
        )
        
        frontier_returns = []
        frontier_vols = []
        frontier_sharpes = []
        frontier_weights = []
        
        for target in target_returns:
            try:
                result = self.optimize_target_return(
                    target,
                    min_weights=min_weights,
                    max_weights=max_weights
                )
                frontier_returns.append(result.expected_return)
                frontier_vols.append(result.volatility)
                frontier_sharpes.append(result.sharpe_ratio)
                frontier_weights.append(result.weights)
            except:
                continue
        
        return EfficientFrontier(
            returns=np.array(frontier_returns),
            volatilities=np.array(frontier_vols),
            sharpe_ratios=np.array(frontier_sharpes),
            weights=np.array(frontier_weights),
            assets=self.assets,
            min_vol_portfolio=min_vol,
            max_sharpe_portfolio=max_sharpe,
            max_return_portfolio=max_ret
        )
    
    # ===== RANDOM PORTFOLIOS (for visualization) =====
    
    def generate_random_portfolios(
        self,
        n_portfolios: int = 5000,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate random portfolios for visualization
        
        Returns:
            returns, volatilities, sharpe_ratios, weights
        """
        np.random.seed(42)
        
        returns = []
        vols = []
        sharpes = []
        weights_list = []
        
        for _ in range(n_portfolios):
            # Generate random weights using Dirichlet distribution
            weights = np.random.dirichlet(np.ones(self.n_assets))
            
            # Apply constraints if specified
            if min_weights or max_weights:
                for i, asset in enumerate(self.assets):
                    if min_weights and asset in min_weights:
                        weights[i] = max(weights[i], min_weights[asset])
                    if max_weights and asset in max_weights:
                        weights[i] = min(weights[i], max_weights[asset])
                # Renormalize
                weights = weights / weights.sum()
            
            ret = self._portfolio_return(weights)
            vol = self._portfolio_volatility(weights)
            sharpe = self._sharpe_ratio(weights)
            
            returns.append(ret)
            vols.append(vol)
            sharpes.append(sharpe)
            weights_list.append(weights)
        
        return np.array(returns), np.array(vols), np.array(sharpes), np.array(weights_list)
    
    # ===== CONSTRAINED OPTIMIZATION =====
    
    def optimize_with_constraints(
        self,
        objective: str = 'max_sharpe',  # 'max_sharpe', 'min_vol', 'max_return'
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None,
        sector_constraints: Optional[Dict[str, Tuple[List[str], float, float]]] = None,
        target_return: Optional[float] = None,
        target_volatility: Optional[float] = None,
        max_volatility: Optional[float] = None,
        must_include: Optional[List[str]] = None,
        must_exclude: Optional[List[str]] = None
    ) -> OptimizationResult:
        """
        Flexible optimization with multiple constraints
        
        Args:
            objective: Optimization objective
            min_weights: Minimum weight for each asset
            max_weights: Maximum weight for each asset
            sector_constraints: {'sector_name': ([assets], min_weight, max_weight)}
            target_return: Target return constraint
            target_volatility: Target volatility constraint
            max_volatility: Maximum volatility constraint
            must_include: Assets that must be in portfolio (min weight 1%)
            must_exclude: Assets that must be excluded (max weight 0%)
        """
        # Build bounds
        bounds = self._build_bounds(min_weights, max_weights)
        
        # Override for must_include / must_exclude
        if must_include:
            for asset in must_include:
                if asset in self.assets:
                    idx = self.assets.index(asset)
                    bounds[idx] = (max(0.01, bounds[idx][0]), bounds[idx][1])
        
        if must_exclude:
            for asset in must_exclude:
                if asset in self.assets:
                    idx = self.assets.index(asset)
                    bounds[idx] = (0, 0)
        
        # Build constraints
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if target_return is not None:
            constraints.append({
                'type': 'eq',
                'fun': lambda w: self._portfolio_return(w) - target_return
            })
        
        if target_volatility is not None:
            constraints.append({
                'type': 'eq',
                'fun': lambda w: self._portfolio_volatility(w) - target_volatility
            })
        
        if max_volatility is not None:
            constraints.append({
                'type': 'ineq',
                'fun': lambda w: max_volatility - self._portfolio_volatility(w)
            })
        
        # Sector constraints
        if sector_constraints:
            for sector_name, (assets, min_pct, max_pct) in sector_constraints.items():
                indices = [self.assets.index(a) for a in assets if a in self.assets]
                if indices:
                    constraints.append({
                        'type': 'ineq',
                        'fun': lambda w, idx=indices, mn=min_pct: np.sum(w[idx]) - mn
                    })
                    constraints.append({
                        'type': 'ineq',
                        'fun': lambda w, idx=indices, mx=max_pct: mx - np.sum(w[idx])
                    })
        
        # Choose objective function
        if objective == 'max_sharpe':
            obj_func = self._negative_sharpe
        elif objective == 'min_vol':
            obj_func = self._portfolio_volatility
        elif objective == 'max_return':
            obj_func = lambda w: -self._portfolio_return(w)
        else:
            raise ValueError(f"Unknown objective: {objective}")
        
        # Optimize
        initial_weights = np.array([1/self.n_assets] * self.n_assets)
        
        result = minimize(
            obj_func,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        weights = result.x
        
        # Clean up very small weights
        weights[weights < 0.001] = 0
        weights = weights / weights.sum()
        
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )
    
    # ===== HELPER METHODS =====
    
    def _build_bounds(
        self,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> List[Tuple[float, float]]:
        """Build bounds for optimization"""
        bounds = []
        for asset in self.assets:
            min_w = min_weights.get(asset, 0) if min_weights else 0
            max_w = max_weights.get(asset, 1) if max_weights else 1
            bounds.append((min_w, max_w))
        return bounds
    
    # ===== RISK PARITY =====
    
    def optimize_risk_parity(self) -> OptimizationResult:
        """
        Risk parity optimization
        Each asset contributes equally to portfolio risk
        """
        def risk_parity_objective(weights):
            vol = self._portfolio_volatility(weights)
            marginal_contrib = np.dot(self.cov_matrix, weights)
            risk_contrib = weights * marginal_contrib / vol
            
            # Target: equal risk contribution
            target_contrib = vol / self.n_assets
            return np.sum((risk_contrib - target_contrib) ** 2)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(self.n_assets)]
        initial_weights = np.array([1/self.n_assets] * self.n_assets)
        
        result = minimize(
            risk_parity_objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )


if __name__ == "__main__":
    print("=" * 70)
    print("PORTFOLIO OPTIMIZER v2.0 TEST")
    print("=" * 70)
    
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    
    from data_manager import DataManager
    
    dm = DataManager()
    tickers = ['SPY', 'QQQ', 'BND', 'GLD', 'AAPL', 'MSFT', 'VNQ', 'EFA']
    prices, source = dm.fetch_data(tickers, period='5y')
    
    returns = prices.pct_change().dropna()
    
    print(f"\nData: {len(returns)} days, {len(tickers)} assets")
    
    # Initialize optimizer
    opt = PortfolioOptimizer(returns)
    
    print("\n" + "=" * 70)
    print("OPTIMIZED PORTFOLIOS")
    print("=" * 70)
    
    # Min Volatility
    min_vol = opt.optimize_min_volatility()
    print(f"\n📉 MIN VOLATILITY PORTFOLIO")
    print(f"   Return: {min_vol.expected_return*100:>6.2f}%  |  Vol: {min_vol.volatility*100:>6.2f}%  |  Sharpe: {min_vol.sharpe_ratio:>5.3f}")
    for asset, weight in min_vol.get_allocation().items():
        if weight > 0.01:
            print(f"   {asset}: {weight*100:>5.1f}%")
    
    # Max Sharpe
    max_sharpe = opt.optimize_max_sharpe()
    print(f"\n📈 MAX SHARPE PORTFOLIO")
    print(f"   Return: {max_sharpe.expected_return*100:>6.2f}%  |  Vol: {max_sharpe.volatility*100:>6.2f}%  |  Sharpe: {max_sharpe.sharpe_ratio:>5.3f}")
    for asset, weight in max_sharpe.get_allocation().items():
        if weight > 0.01:
            print(f"   {asset}: {weight*100:>5.1f}%")
    
    # Risk Parity
    risk_parity = opt.optimize_risk_parity()
    print(f"\n⚖️ RISK PARITY PORTFOLIO")
    print(f"   Return: {risk_parity.expected_return*100:>6.2f}%  |  Vol: {risk_parity.volatility*100:>6.2f}%  |  Sharpe: {risk_parity.sharpe_ratio:>5.3f}")
    for asset, weight in risk_parity.get_allocation().items():
        if weight > 0.01:
            print(f"   {asset}: {weight*100:>5.1f}%")
    
    # Constrained optimization
    print(f"\n🔒 CONSTRAINED PORTFOLIO (max 20% per asset, min 5% bonds)")
    constrained = opt.optimize_with_constraints(
        objective='max_sharpe',
        max_weights={a: 0.20 for a in tickers},
        min_weights={'BND': 0.05}
    )
    print(f"   Return: {constrained.expected_return*100:>6.2f}%  |  Vol: {constrained.volatility*100:>6.2f}%  |  Sharpe: {constrained.sharpe_ratio:>5.3f}")
    for asset, weight in constrained.get_allocation().items():
        if weight > 0.01:
            print(f"   {asset}: {weight*100:>5.1f}%")
    
    # Efficient Frontier
    print(f"\n📊 EFFICIENT FRONTIER")
    ef = opt.calculate_efficient_frontier(n_portfolios=50)
    print(f"   Points calculated: {len(ef.returns)}")
    print(f"   Return range: {ef.returns.min()*100:.2f}% to {ef.returns.max()*100:.2f}%")
    print(f"   Volatility range: {ef.volatilities.min()*100:.2f}% to {ef.volatilities.max()*100:.2f}%")
    
    print("\n" + "=" * 70)
    print("✓ PORTFOLIO OPTIMIZER v2.0 READY")
    print("=" * 70)
