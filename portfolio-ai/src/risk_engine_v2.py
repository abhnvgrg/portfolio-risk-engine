"""
Advanced Risk Engine v2.0
Professional-grade risk analytics: VaR, CVaR, Monte Carlo, Factor Analysis
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


class VaRMethod(Enum):
    PARAMETRIC = "parametric"
    HISTORICAL = "historical"
    MONTE_CARLO = "monte_carlo"


@dataclass
class RiskMetrics:
    """Complete risk metrics for a portfolio"""
    # Basic metrics
    expected_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    
    # VaR metrics
    var_95: float
    var_99: float
    cvar_95: float  # Conditional VaR / Expected Shortfall
    cvar_99: float
    
    # Distribution metrics
    skewness: float
    kurtosis: float
    
    # Factor metrics (optional)
    beta: Optional[float] = None
    alpha: Optional[float] = None
    r_squared: Optional[float] = None
    treynor_ratio: Optional[float] = None
    information_ratio: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo simulation"""
    paths: np.ndarray  # Shape: (n_simulations, n_days)
    final_values: np.ndarray
    mean_final: float
    median_final: float
    percentile_5: float
    percentile_25: float
    percentile_75: float
    percentile_95: float
    probability_loss: float
    probability_gain_20pct: float
    expected_shortfall: float


class AdvancedRiskEngine:
    """
    Professional-grade risk engine with:
    - Multiple VaR methodologies
    - Monte Carlo simulation
    - Factor analysis (CAPM, Fama-French)
    - Distribution analysis
    - Supports both US and Indian markets
    """
    
    def __init__(
        self, 
        prices: pd.DataFrame,
        benchmark_ticker: str = None,  # Auto-detect if None
        risk_free_rate: float = None,  # Auto-detect if None
        market: str = None  # 'US', 'INDIA', or None for auto-detect
    ):
        """
        Initialize risk engine
        
        Args:
            prices: DataFrame of asset prices
            benchmark_ticker: Ticker for market benchmark (auto-detect if None)
            risk_free_rate: Annual risk-free rate (auto-detect if None)
            market: Market type ('US', 'INDIA', or None for auto)
        """
        self.prices = prices
        self.returns = prices.pct_change().dropna()
        self.log_returns = np.log(prices / prices.shift(1)).dropna()
        
        # Auto-detect market
        if market is None:
            market = self._detect_market(list(prices.columns))
        self.market = market
        
        # Set appropriate risk-free rate
        if risk_free_rate is None:
            self.risk_free_rate = 0.065 if market == 'INDIA' else 0.045  # India ~6.5%, US ~4.5%
        else:
            self.risk_free_rate = risk_free_rate
        self.daily_rf = self.risk_free_rate / 252
        
        # Set appropriate benchmark
        if benchmark_ticker is None:
            benchmark_ticker = '^NSEI' if market == 'INDIA' else 'SPY'
        
        # Extract benchmark if available
        if benchmark_ticker in self.returns.columns:
            self.benchmark_returns = self.returns[benchmark_ticker]
            self.benchmark_ticker = benchmark_ticker
            self.has_benchmark = True
        else:
            self.benchmark_returns = None
            self.benchmark_ticker = None
            self.has_benchmark = False
        
        # Pre-calculate statistics
        self.mean_returns = self.returns.mean()
        self.cov_matrix = self.returns.cov()
        self.corr_matrix = self.returns.corr()
        
        self.n_assets = len(prices.columns)
        self.n_days = len(self.returns)
    
    def _detect_market(self, tickers: List[str]) -> str:
        """Detect if portfolio is US, Indian, or mixed"""
        indian_count = sum(1 for t in tickers if '.NS' in t or '.BO' in t or t.startswith('^N') or t.startswith('^BSE'))
        if indian_count > len(tickers) / 2:
            return 'INDIA'
        return 'US'
        
    # ===== BASIC METRICS =====
    
    def portfolio_return(self, weights: np.ndarray, annualize: bool = True) -> float:
        """Calculate portfolio expected return"""
        daily_ret = np.dot(weights, self.mean_returns)
        return daily_ret * 252 if annualize else daily_ret
    
    def portfolio_volatility(self, weights: np.ndarray, annualize: bool = True) -> float:
        """Calculate portfolio volatility"""
        daily_var = np.dot(weights.T, np.dot(self.cov_matrix, weights))
        daily_vol = np.sqrt(daily_var)
        return daily_vol * np.sqrt(252) if annualize else daily_vol
    
    def sharpe_ratio(self, weights: np.ndarray) -> float:
        """Calculate Sharpe ratio"""
        ret = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        return (ret - self.risk_free_rate) / vol if vol > 0 else 0
    
    def sortino_ratio(self, weights: np.ndarray) -> float:
        """Calculate Sortino ratio (penalizes only downside volatility)"""
        portfolio_returns = (self.returns @ weights)
        excess_returns = portfolio_returns - self.daily_rf
        
        # Downside deviation - only negative returns
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = np.sqrt((downside_returns ** 2).mean()) * np.sqrt(252)
        
        annual_excess = excess_returns.mean() * 252
        return annual_excess / downside_std if downside_std > 0 else 0
    
    def max_drawdown(self, weights: np.ndarray) -> float:
        """Calculate maximum drawdown"""
        portfolio_returns = (self.returns @ weights)
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdowns = (cumulative - running_max) / running_max
        return drawdowns.min()
    
    def calmar_ratio(self, weights: np.ndarray) -> float:
        """Calculate Calmar ratio (return / max drawdown)"""
        ret = self.portfolio_return(weights)
        mdd = abs(self.max_drawdown(weights))
        return ret / mdd if mdd > 0 else 0
    
    # ===== VALUE AT RISK =====
    
    def var_parametric(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        horizon_days: int = 1
    ) -> float:
        """
        Parametric VaR (assumes normal distribution)
        
        Args:
            weights: Portfolio weights
            confidence: Confidence level (0.95 = 95%)
            horizon_days: Time horizon in days
            
        Returns:
            VaR as a positive number (potential loss)
        """
        portfolio_vol = self.portfolio_volatility(weights, annualize=False)
        portfolio_mean = self.portfolio_return(weights, annualize=False)
        
        # Scale to horizon
        vol_horizon = portfolio_vol * np.sqrt(horizon_days)
        mean_horizon = portfolio_mean * horizon_days
        
        # Z-score for confidence level
        z_score = stats.norm.ppf(1 - confidence)
        
        # VaR = -( mean + z * vol )
        var = -(mean_horizon + z_score * vol_horizon)
        return var
    
    def var_historical(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        horizon_days: int = 1
    ) -> float:
        """
        Historical VaR (uses actual return distribution)
        """
        portfolio_returns = (self.returns @ weights)
        
        # Scale to horizon (simple scaling)
        if horizon_days > 1:
            # Use rolling returns for longer horizons
            rolling_returns = portfolio_returns.rolling(horizon_days).sum().dropna()
        else:
            rolling_returns = portfolio_returns
        
        # VaR is the negative of the percentile
        var = -np.percentile(rolling_returns, (1 - confidence) * 100)
        return var
    
    def var_monte_carlo(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        horizon_days: int = 1,
        n_simulations: int = 10000
    ) -> float:
        """
        Monte Carlo VaR
        """
        mc_result = self.monte_carlo_simulation(
            weights, 
            horizon_days=horizon_days,
            n_simulations=n_simulations
        )
        
        # Calculate returns from final values
        returns = mc_result.final_values - 1  # Assuming starting value of 1
        var = -np.percentile(returns, (1 - confidence) * 100)
        return var
    
    def cvar(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        method: VaRMethod = VaRMethod.HISTORICAL
    ) -> float:
        """
        Conditional VaR (Expected Shortfall)
        Average loss beyond VaR threshold
        """
        portfolio_returns = (self.returns @ weights)
        
        if method == VaRMethod.HISTORICAL:
            var = self.var_historical(weights, confidence)
            # CVaR is the mean of returns worse than VaR
            tail_returns = portfolio_returns[portfolio_returns < -var]
            if len(tail_returns) == 0:
                return var
            return -tail_returns.mean()
        
        elif method == VaRMethod.PARAMETRIC:
            # For normal distribution: CVaR = mean - vol * phi(z) / (1-confidence)
            portfolio_vol = self.portfolio_volatility(weights, annualize=False)
            portfolio_mean = self.portfolio_return(weights, annualize=False)
            z = stats.norm.ppf(1 - confidence)
            pdf_z = stats.norm.pdf(z)
            cvar = -(portfolio_mean - portfolio_vol * pdf_z / (1 - confidence))
            return cvar
        
        else:
            return self.var_monte_carlo(weights, confidence)
    
    # ===== MONTE CARLO SIMULATION =====
    
    def monte_carlo_simulation(
        self,
        weights: np.ndarray,
        initial_value: float = 1.0,
        horizon_days: int = 252,
        n_simulations: int = 10000
    ) -> MonteCarloResult:
        """
        Run Monte Carlo simulation for portfolio
        
        Uses Geometric Brownian Motion with parameters estimated from historical data
        """
        # Portfolio parameters
        portfolio_returns = (self.returns @ weights)
        mu = portfolio_returns.mean()
        sigma = portfolio_returns.std()
        
        # Generate random paths
        np.random.seed(42)  # For reproducibility
        
        # Generate random shocks
        dt = 1  # Daily
        Z = np.random.standard_normal((n_simulations, horizon_days))
        
        # Simulate paths using GBM
        # S(t+1) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
        drift = (mu - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        
        log_returns = drift + diffusion
        paths = initial_value * np.exp(np.cumsum(log_returns, axis=1))
        
        # Add initial value
        paths = np.column_stack([np.full(n_simulations, initial_value), paths])
        
        final_values = paths[:, -1]
        
        return MonteCarloResult(
            paths=paths,
            final_values=final_values,
            mean_final=np.mean(final_values),
            median_final=np.median(final_values),
            percentile_5=np.percentile(final_values, 5),
            percentile_25=np.percentile(final_values, 25),
            percentile_75=np.percentile(final_values, 75),
            percentile_95=np.percentile(final_values, 95),
            probability_loss=np.mean(final_values < initial_value),
            probability_gain_20pct=np.mean(final_values > initial_value * 1.20),
            expected_shortfall=-np.mean(final_values[final_values < np.percentile(final_values, 5)] - initial_value) / initial_value
        )
    
    # ===== FACTOR ANALYSIS =====
    
    def factor_analysis(self, weights: np.ndarray) -> Dict:
        """
        CAPM factor analysis
        Calculate alpha, beta, R-squared
        """
        if not self.has_benchmark:
            return {}
        
        portfolio_returns = (self.returns @ weights)
        excess_portfolio = portfolio_returns - self.daily_rf
        excess_market = self.benchmark_returns - self.daily_rf
        
        # Linear regression: R_p - R_f = alpha + beta * (R_m - R_f)
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            excess_market, 
            excess_portfolio
        )
        
        beta = slope
        alpha = intercept * 252  # Annualize
        r_squared = r_value ** 2
        
        # Treynor ratio
        annual_excess = excess_portfolio.mean() * 252
        treynor = annual_excess / beta if beta != 0 else 0
        
        # Information ratio (vs benchmark)
        tracking_error = (portfolio_returns - self.benchmark_returns).std() * np.sqrt(252)
        active_return = (portfolio_returns.mean() - self.benchmark_returns.mean()) * 252
        info_ratio = active_return / tracking_error if tracking_error > 0 else 0
        
        return {
            'beta': beta,
            'alpha': alpha,
            'r_squared': r_squared,
            'treynor_ratio': treynor,
            'information_ratio': info_ratio,
            'tracking_error': tracking_error
        }
    
    # ===== DISTRIBUTION ANALYSIS =====
    
    def distribution_metrics(self, weights: np.ndarray) -> Dict:
        """Analyze return distribution"""
        portfolio_returns = (self.returns @ weights)
        
        return {
            'skewness': stats.skew(portfolio_returns),
            'kurtosis': stats.kurtosis(portfolio_returns),  # Excess kurtosis
            'jarque_bera_stat': stats.jarque_bera(portfolio_returns)[0],
            'jarque_bera_pvalue': stats.jarque_bera(portfolio_returns)[1],
            'is_normal': stats.jarque_bera(portfolio_returns)[1] > 0.05
        }
    
    # ===== COMPREHENSIVE ANALYSIS =====
    
    def full_analysis(self, weights: np.ndarray) -> RiskMetrics:
        """
        Run complete risk analysis
        """
        # Basic metrics
        exp_return = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        sharpe = self.sharpe_ratio(weights)
        sortino = self.sortino_ratio(weights)
        mdd = self.max_drawdown(weights)
        
        # VaR/CVaR
        var_95 = self.var_historical(weights, 0.95)
        var_99 = self.var_historical(weights, 0.99)
        cvar_95 = self.cvar(weights, 0.95)
        cvar_99 = self.cvar(weights, 0.99)
        
        # Distribution
        dist = self.distribution_metrics(weights)
        
        # Factor analysis
        factors = self.factor_analysis(weights)
        
        return RiskMetrics(
            expected_return=exp_return,
            volatility=vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=mdd,
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            skewness=dist['skewness'],
            kurtosis=dist['kurtosis'],
            beta=factors.get('beta'),
            alpha=factors.get('alpha'),
            r_squared=factors.get('r_squared'),
            treynor_ratio=factors.get('treynor_ratio'),
            information_ratio=factors.get('information_ratio')
        )
    
    # ===== CORRELATION ANALYSIS =====
    
    def correlation_analysis(self) -> Dict:
        """Analyze asset correlations"""
        corr = self.corr_matrix
        
        # Find highest and lowest correlations
        corr_values = []
        for i in range(len(corr.columns)):
            for j in range(i+1, len(corr.columns)):
                corr_values.append({
                    'asset1': corr.columns[i],
                    'asset2': corr.columns[j],
                    'correlation': corr.iloc[i, j]
                })
        
        corr_df = pd.DataFrame(corr_values).sort_values('correlation')
        
        return {
            'correlation_matrix': corr,
            'highest_correlations': corr_df.tail(5).to_dict('records'),
            'lowest_correlations': corr_df.head(5).to_dict('records'),
            'average_correlation': corr.values[np.triu_indices_from(corr.values, 1)].mean()
        }
    
    # ===== ROLLING METRICS =====
    
    def rolling_metrics(
        self, 
        weights: np.ndarray, 
        window: int = 60
    ) -> pd.DataFrame:
        """Calculate rolling risk metrics"""
        portfolio_returns = (self.returns @ weights)
        
        rolling = pd.DataFrame(index=portfolio_returns.index[window:])
        
        rolling['return_ann'] = portfolio_returns.rolling(window).mean() * 252
        rolling['volatility_ann'] = portfolio_returns.rolling(window).std() * np.sqrt(252)
        rolling['sharpe'] = rolling['return_ann'] / rolling['volatility_ann']
        
        # Rolling VaR
        rolling['var_95'] = portfolio_returns.rolling(window).apply(
            lambda x: -np.percentile(x, 5), raw=True
        )
        
        # Rolling max drawdown
        def rolling_mdd(returns):
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            return drawdown.min()
        
        rolling['max_drawdown'] = portfolio_returns.rolling(window).apply(
            rolling_mdd, raw=False
        )
        
        return rolling.dropna()


if __name__ == "__main__":
    print("=" * 70)
    print("ADVANCED RISK ENGINE v2.0 TEST")
    print("=" * 70)
    
    # Create sample data
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    
    from data_manager import DataManager
    
    dm = DataManager()
    tickers = ['SPY', 'QQQ', 'BND', 'GLD', 'AAPL', 'MSFT']
    prices, source = dm.fetch_data(tickers, period='3y')
    
    print(f"\nData source: {source.value}")
    print(f"Prices shape: {prices.shape}")
    
    # Initialize risk engine
    engine = AdvancedRiskEngine(prices, benchmark_ticker='SPY')
    
    # Test with equal weights
    weights = np.array([1/6] * 6)
    
    print("\n" + "=" * 70)
    print("RISK METRICS (Equal Weight Portfolio)")
    print("=" * 70)
    
    metrics = engine.full_analysis(weights)
    
    print(f"\n📈 RETURN METRICS")
    print(f"   Expected Return:  {metrics.expected_return*100:>8.2f}%")
    print(f"   Volatility:       {metrics.volatility*100:>8.2f}%")
    print(f"   Sharpe Ratio:     {metrics.sharpe_ratio:>8.3f}")
    print(f"   Sortino Ratio:    {metrics.sortino_ratio:>8.3f}")
    print(f"   Max Drawdown:     {metrics.max_drawdown*100:>8.2f}%")
    
    print(f"\n⚠️ RISK METRICS (Value at Risk)")
    print(f"   VaR (95%):        {metrics.var_95*100:>8.2f}% daily")
    print(f"   VaR (99%):        {metrics.var_99*100:>8.2f}% daily")
    print(f"   CVaR (95%):       {metrics.cvar_95*100:>8.2f}% daily")
    print(f"   CVaR (99%):       {metrics.cvar_99*100:>8.2f}% daily")
    
    print(f"\n📊 DISTRIBUTION")
    print(f"   Skewness:         {metrics.skewness:>8.3f}")
    print(f"   Kurtosis:         {metrics.kurtosis:>8.3f}")
    
    if metrics.beta is not None:
        print(f"\n📉 FACTOR ANALYSIS (vs SPY)")
        print(f"   Beta:             {metrics.beta:>8.3f}")
        print(f"   Alpha:            {metrics.alpha*100:>8.2f}%")
        print(f"   R-squared:        {metrics.r_squared:>8.3f}")
        print(f"   Treynor Ratio:    {metrics.treynor_ratio:>8.3f}")
        print(f"   Information Ratio:{metrics.information_ratio:>8.3f}")
    
    # Monte Carlo
    print(f"\n🎲 MONTE CARLO SIMULATION (1 Year, 10,000 paths)")
    mc = engine.monte_carlo_simulation(weights, initial_value=100000, horizon_days=252)
    print(f"   Starting Value:   $100,000")
    print(f"   Mean Final:       ${mc.mean_final:>12,.2f}")
    print(f"   Median Final:     ${mc.median_final:>12,.2f}")
    print(f"   5th Percentile:   ${mc.percentile_5:>12,.2f}")
    print(f"   95th Percentile:  ${mc.percentile_95:>12,.2f}")
    print(f"   Prob. of Loss:    {mc.probability_loss*100:>8.1f}%")
    print(f"   Prob. Gain >20%:  {mc.probability_gain_20pct*100:>8.1f}%")
    
    print("\n" + "=" * 70)
    print("✓ ADVANCED RISK ENGINE v2.0 READY")
    print("=" * 70)
