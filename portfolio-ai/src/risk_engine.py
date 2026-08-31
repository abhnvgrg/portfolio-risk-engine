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
    expected_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    
    skewness: float
    kurtosis: float
    
    beta: Optional[float] = None
    alpha: Optional[float] = None
    r_squared: Optional[float] = None
    treynor_ratio: Optional[float] = None
    information_ratio: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class MonteCarloResult:
    paths: np.ndarray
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
    def __init__(
        self, 
        prices: pd.DataFrame,
        benchmark_ticker: str = None,
        risk_free_rate: float = None,
        market: str = None
    ):
        self.prices = prices
        self.returns = prices.pct_change().dropna()
        self.log_returns = np.log(prices / prices.shift(1)).dropna()
        
        if market is None:
            market = self._detect_market(list(prices.columns))
        self.market = market
        
        if risk_free_rate is None:
            self.risk_free_rate = 0.065 if market == 'INDIA' else 0.045
        else:
            self.risk_free_rate = risk_free_rate
        self.daily_rf = self.risk_free_rate / 252
        
        if benchmark_ticker is None:
            benchmark_ticker = '^NSEI' if market == 'INDIA' else 'SPY'
        
        if benchmark_ticker in self.returns.columns:
            self.benchmark_returns = self.returns[benchmark_ticker]
            self.benchmark_ticker = benchmark_ticker
            self.has_benchmark = True
        else:
            self.benchmark_returns = None
            self.benchmark_ticker = None
            self.has_benchmark = False
        
        self.mean_returns = self.returns.mean()
        self.cov_matrix = self.returns.cov()
        self.corr_matrix = self.returns.corr()
        
        self.n_assets = len(prices.columns)
        self.n_days = len(self.returns)
    
    def _detect_market(self, tickers: List[str]) -> str:
        indian_count = sum(1 for t in tickers if '.NS' in t or '.BO' in t or t.startswith('^N') or t.startswith('^BSE'))
        if indian_count > len(tickers) / 2:
            return 'INDIA'
        return 'US'
        
    
    def portfolio_return(self, weights: np.ndarray, annualize: bool = True) -> float:
        daily_ret = np.dot(weights, self.mean_returns)
        return daily_ret * 252 if annualize else daily_ret
    
    def portfolio_volatility(self, weights: np.ndarray, annualize: bool = True) -> float:
        daily_var = np.dot(weights.T, np.dot(self.cov_matrix, weights))
        daily_vol = np.sqrt(daily_var)
        return daily_vol * np.sqrt(252) if annualize else daily_vol
    
    def sharpe_ratio(self, weights: np.ndarray) -> float:
        ret = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        return (ret - self.risk_free_rate) / vol if vol > 0 else 0
    
    def sortino_ratio(self, weights: np.ndarray) -> float:
        portfolio_returns = (self.returns @ weights)
        excess_returns = portfolio_returns - self.daily_rf
        
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = np.sqrt((downside_returns ** 2).mean()) * np.sqrt(252)
        
        annual_excess = excess_returns.mean() * 252
        return annual_excess / downside_std if downside_std > 0 else 0
    
    def max_drawdown(self, weights: np.ndarray) -> float:
        portfolio_returns = (self.returns @ weights)
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdowns = (cumulative - running_max) / running_max
        return drawdowns.min()
    
    def calmar_ratio(self, weights: np.ndarray) -> float:
        ret = self.portfolio_return(weights)
        mdd = abs(self.max_drawdown(weights))
        return ret / mdd if mdd > 0 else 0
    
    
    def var_parametric(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        horizon_days: int = 1
    ) -> float:
        portfolio_vol = self.portfolio_volatility(weights, annualize=False)
        portfolio_mean = self.portfolio_return(weights, annualize=False)
        
        vol_horizon = portfolio_vol * np.sqrt(horizon_days)
        mean_horizon = portfolio_mean * horizon_days
        
        z_score = stats.norm.ppf(1 - confidence)
        
        var = -(mean_horizon + z_score * vol_horizon)
        return var
    
    def var_historical(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        horizon_days: int = 1
    ) -> float:
        portfolio_returns = (self.returns @ weights)
        
        if horizon_days > 1:
            rolling_returns = portfolio_returns.rolling(horizon_days).sum().dropna()
        else:
            rolling_returns = portfolio_returns
        
        var = -np.percentile(rolling_returns, (1 - confidence) * 100)
        return var
    
    def var_monte_carlo(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        horizon_days: int = 1,
        n_simulations: int = 10000
    ) -> float:
        mc_result = self.monte_carlo_simulation(
            weights, 
            horizon_days=horizon_days,
            n_simulations=n_simulations
        )
        
        returns = mc_result.final_values - 1
        var = -np.percentile(returns, (1 - confidence) * 100)
        return var
    
    def cvar(
        self, 
        weights: np.ndarray, 
        confidence: float = 0.95,
        method: VaRMethod = VaRMethod.HISTORICAL
    ) -> float:
        portfolio_returns = (self.returns @ weights)
        
        if method == VaRMethod.HISTORICAL:
            var = self.var_historical(weights, confidence)
            tail_returns = portfolio_returns[portfolio_returns < -var]
            if len(tail_returns) == 0:
                return var
            return -tail_returns.mean()
        
        elif method == VaRMethod.PARAMETRIC:
            portfolio_vol = self.portfolio_volatility(weights, annualize=False)
            portfolio_mean = self.portfolio_return(weights, annualize=False)
            z = stats.norm.ppf(1 - confidence)
            pdf_z = stats.norm.pdf(z)
            cvar = -(portfolio_mean - portfolio_vol * pdf_z / (1 - confidence))
            return cvar
        
        else:
            return self.var_monte_carlo(weights, confidence)
    
    
    def monte_carlo_simulation(
        self,
        weights: np.ndarray,
        initial_value: float = 1.0,
        horizon_days: int = 252,
        n_simulations: int = 10000
    ) -> MonteCarloResult:
        portfolio_returns = (self.returns @ weights)
        mu = portfolio_returns.mean()
        sigma = portfolio_returns.std()
        
        np.random.seed(42)
        
        dt = 1
        Z = np.random.standard_normal((n_simulations, horizon_days))
        
        drift = (mu - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        
        log_returns = drift + diffusion
        paths = initial_value * np.exp(np.cumsum(log_returns, axis=1))
        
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
    
    
    def factor_analysis(self, weights: np.ndarray) -> Dict:
        if not self.has_benchmark:
            return {}
        
        portfolio_returns = (self.returns @ weights)
        excess_portfolio = portfolio_returns - self.daily_rf
        excess_market = self.benchmark_returns - self.daily_rf
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            excess_market, 
            excess_portfolio
        )
        
        beta = slope
        alpha = intercept * 252
        r_squared = r_value ** 2
        
        annual_excess = excess_portfolio.mean() * 252
        treynor = annual_excess / beta if beta != 0 else 0
        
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
    
    
    def distribution_metrics(self, weights: np.ndarray) -> Dict:
        portfolio_returns = (self.returns @ weights)
        
        return {
            'skewness': stats.skew(portfolio_returns),
            'kurtosis': stats.kurtosis(portfolio_returns),
            'jarque_bera_stat': stats.jarque_bera(portfolio_returns)[0],
            'jarque_bera_pvalue': stats.jarque_bera(portfolio_returns)[1],
            'is_normal': stats.jarque_bera(portfolio_returns)[1] > 0.05
        }
    
    
    def full_analysis(self, weights: np.ndarray) -> RiskMetrics:
        exp_return = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        sharpe = self.sharpe_ratio(weights)
        sortino = self.sortino_ratio(weights)
        mdd = self.max_drawdown(weights)
        
        var_95 = self.var_historical(weights, 0.95)
        var_99 = self.var_historical(weights, 0.99)
        cvar_95 = self.cvar(weights, 0.95)
        cvar_99 = self.cvar(weights, 0.99)
        
        dist = self.distribution_metrics(weights)
        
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
    
    
    def correlation_analysis(self) -> Dict:
        corr = self.corr_matrix
        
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
    
    
    def rolling_metrics(
        self, 
        weights: np.ndarray, 
        window: int = 60
    ) -> pd.DataFrame:
        portfolio_returns = (self.returns @ weights)
        
        rolling = pd.DataFrame(index=portfolio_returns.index[window:])
        
        rolling['return_ann'] = portfolio_returns.rolling(window).mean() * 252
        rolling['volatility_ann'] = portfolio_returns.rolling(window).std() * np.sqrt(252)
        rolling['sharpe'] = rolling['return_ann'] / rolling['volatility_ann']
        
        rolling['var_95'] = portfolio_returns.rolling(window).apply(
            lambda x: -np.percentile(x, 5), raw=True
        )
        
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
    
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    
    from data_manager import DataManager
    
    dm = DataManager()
    tickers = ['SPY', 'QQQ', 'BND', 'GLD', 'AAPL', 'MSFT']
    prices, source = dm.fetch_data(tickers, period='3y')
    
    print(f"\nData source: {source.value}")
    print(f"Prices shape: {prices.shape}")
    
    engine = AdvancedRiskEngine(prices, benchmark_ticker='SPY')
    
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
