import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class OptimizationResult:
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    assets: List[str]
    
    def get_allocation(self) -> Dict[str, float]:
        return dict(zip(self.assets, self.weights, strict=True))
    
    def get_allocation_pct(self) -> Dict[str, float]:
        return {asset: weight * 100 for asset, weight in zip(self.assets, self.weights, strict=True)}


@dataclass
class EfficientFrontier:
    returns: np.ndarray
    volatilities: np.ndarray
    sharpe_ratios: np.ndarray
    weights: np.ndarray
    assets: List[str]
    
    min_vol_portfolio: OptimizationResult
    max_sharpe_portfolio: OptimizationResult
    max_return_portfolio: OptimizationResult


class PortfolioOptimizer:
    def __init__(
        self,
        returns: pd.DataFrame,
        risk_free_rate: float = 0.05
    ):
        self.returns = returns
        self.assets = list(returns.columns)
        self.n_assets = len(self.assets)
        self.mean_returns = returns.mean() * 252
        self.cov_matrix = returns.cov() * 252
        self.risk_free_rate = risk_free_rate
        
    def _portfolio_return(self, weights: np.ndarray) -> float:
        return np.dot(weights, self.mean_returns)
    
    def _portfolio_volatility(self, weights: np.ndarray) -> float:
        return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
    
    def _sharpe_ratio(self, weights: np.ndarray) -> float:
        ret = self._portfolio_return(weights)
        vol = self._portfolio_volatility(weights)
        return (ret - self.risk_free_rate) / vol if vol > 0 else 0
    
    def _negative_sharpe(self, weights: np.ndarray) -> float:
        return -self._sharpe_ratio(weights)
    
    
    def optimize_min_volatility(
        self,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None,
        target_return: Optional[float] = None
    ) -> OptimizationResult:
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
        bounds = self._build_bounds(min_weights, max_weights)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if max_volatility is not None:
            constraints.append({
                'type': 'ineq',
                'fun': lambda w: max_volatility - self._portfolio_volatility(w)
            })
        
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
    
    def optimize_target_return(
        self,
        target_return: float,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> OptimizationResult:
        return self.optimize_min_volatility(
            min_weights=min_weights,
            max_weights=max_weights,
            target_return=target_return
        )
    
    def calculate_efficient_frontier(
        self,
        n_portfolios: int = 100,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> EfficientFrontier:
        min_vol = self.optimize_min_volatility(min_weights, max_weights)
        
        max_ret = self.optimize_max_return(min_weights, max_weights)
        
        max_sharpe = self.optimize_max_sharpe(min_weights, max_weights)
        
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
            except Exception:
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
    
    
    def generate_random_portfolios(
        self,
        n_portfolios: int = 5000,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        np.random.seed(42)
        
        returns = []
        vols = []
        sharpes = []
        weights_list = []
        
        for _ in range(n_portfolios):
            weights = np.random.dirichlet(np.ones(self.n_assets))
            
            if min_weights or max_weights:
                for i, asset in enumerate(self.assets):
                    if min_weights and asset in min_weights:
                        weights[i] = max(weights[i], min_weights[asset])
                    if max_weights and asset in max_weights:
                        weights[i] = min(weights[i], max_weights[asset])
                weights = weights / weights.sum()
            
            ret = self._portfolio_return(weights)
            vol = self._portfolio_volatility(weights)
            sharpe = self._sharpe_ratio(weights)
            
            returns.append(ret)
            vols.append(vol)
            sharpes.append(sharpe)
            weights_list.append(weights)
        
        return np.array(returns), np.array(vols), np.array(sharpes), np.array(weights_list)
    
    
    def optimize_with_constraints(
        self,
        objective: str = 'max_sharpe',
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None,
        sector_constraints: Optional[Dict[str, Tuple[List[str], float, float]]] = None,
        target_return: Optional[float] = None,
        target_volatility: Optional[float] = None,
        max_volatility: Optional[float] = None,
        must_include: Optional[List[str]] = None,
        must_exclude: Optional[List[str]] = None
    ) -> OptimizationResult:
        bounds = self._build_bounds(min_weights, max_weights)
        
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
        
        if sector_constraints:
            for assets, min_pct, max_pct in sector_constraints.values():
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
        
        if objective == 'max_sharpe':
            obj_func = self._negative_sharpe
        elif objective == 'min_vol':
            obj_func = self._portfolio_volatility
        elif objective == 'max_return':
            def obj_func(w):
                return -self._portfolio_return(w)
        else:
            raise ValueError(f"Unknown objective: {objective}")
        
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
        
        weights[weights < 0.001] = 0
        weights = weights / weights.sum()
        
        return OptimizationResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._sharpe_ratio(weights),
            assets=self.assets
        )
    
    
    def _build_bounds(
        self,
        min_weights: Optional[Dict[str, float]] = None,
        max_weights: Optional[Dict[str, float]] = None
    ) -> List[Tuple[float, float]]:
        bounds = []
        for asset in self.assets:
            min_w = min_weights.get(asset, 0) if min_weights else 0
            max_w = max_weights.get(asset, 1) if max_weights else 1
            bounds.append((min_w, max_w))
        return bounds
    
    
    def optimize_risk_parity(self) -> OptimizationResult:
        def risk_parity_objective(weights):
            vol = self._portfolio_volatility(weights)
            marginal_contrib = np.dot(self.cov_matrix, weights)
            risk_contrib = weights * marginal_contrib / vol
            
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
