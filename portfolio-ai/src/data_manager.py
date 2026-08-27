"""
Data Manager v2.0
Real market data with multiple sources and user portfolio support
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import json
import os
import requests
from dataclasses import dataclass, asdict
from enum import Enum

class DataSource(Enum):
    YFINANCE = "yfinance"
    CACHE = "cache"
    SYNTHETIC = "synthetic"

class Market(Enum):
    US = "us"
    INDIA = "india"
    MIXED = "mixed"

# Indian market indices
INDIAN_BENCHMARKS = {
    'NIFTY50': '^NSEI',      # Nifty 50 Index
    'SENSEX': '^BSESN',      # BSE Sensex
    'NIFTYBANK': '^NSEBANK', # Nifty Bank
    'NIFTYIT': '^CNXIT',     # Nifty IT
}

# US market indices
US_BENCHMARKS = {
    'SPY': 'SPY',            # S&P 500 ETF
    'SPX': '^GSPC',          # S&P 500 Index
    'DJI': '^DJI',           # Dow Jones
    'NASDAQ': '^IXIC',       # NASDAQ Composite
}

# Top Indian stocks by market cap (NSE tickers)
INDIAN_BLUE_CHIPS = {
    'RELIANCE': 'RELIANCE.NS',    # Reliance Industries
    'TCS': 'TCS.NS',              # Tata Consultancy Services
    'HDFCBANK': 'HDFCBANK.NS',    # HDFC Bank
    'INFY': 'INFY.NS',            # Infosys
    'ICICIBANK': 'ICICIBANK.NS',  # ICICI Bank
    'HINDUNILVR': 'HINDUNILVR.NS', # Hindustan Unilever
    'ITC': 'ITC.NS',              # ITC Limited
    'BHARTIARTL': 'BHARTIARTL.NS', # Bharti Airtel
    'SBIN': 'SBIN.NS',            # State Bank of India
    'LT': 'LT.NS',                # Larsen & Toubro
    'BAJFINANCE': 'BAJFINANCE.NS', # Bajaj Finance
    'KOTAKBANK': 'KOTAKBANK.NS',  # Kotak Mahindra Bank
    'AXISBANK': 'AXISBANK.NS',    # Axis Bank
    'ASIANPAINT': 'ASIANPAINT.NS', # Asian Paints
    'MARUTI': 'MARUTI.NS',        # Maruti Suzuki
    'TATAMOTORS': 'TATAMOTORS.NS', # Tata Motors
    'SUNPHARMA': 'SUNPHARMA.NS',  # Sun Pharma
    'TITAN': 'TITAN.NS',          # Titan Company
    'WIPRO': 'WIPRO.NS',          # Wipro
    'HCLTECH': 'HCLTECH.NS',      # HCL Technologies
    'ADANIENT': 'ADANIENT.NS',    # Adani Enterprises
    'ADANIPORTS': 'ADANIPORTS.NS', # Adani Ports
    'TATASTEEL': 'TATASTEEL.NS',  # Tata Steel
    'POWERGRID': 'POWERGRID.NS',  # Power Grid Corp
    'NTPC': 'NTPC.NS',            # NTPC
    'ONGC': 'ONGC.NS',            # ONGC
    'COALINDIA': 'COALINDIA.NS',  # Coal India
    'JSWSTEEL': 'JSWSTEEL.NS',    # JSW Steel
    'TECHM': 'TECHM.NS',          # Tech Mahindra
    'ULTRACEMCO': 'ULTRACEMCO.NS', # UltraTech Cement
    'DRREDDY': 'DRREDDY.NS',      # Dr. Reddy's
    'CIPLA': 'CIPLA.NS',          # Cipla
    'NESTLEIND': 'NESTLEIND.NS',  # Nestle India
    'BRITANNIA': 'BRITANNIA.NS',  # Britannia Industries
    'DIVISLAB': 'DIVISLAB.NS',    # Divi's Labs
    'EICHERMOT': 'EICHERMOT.NS',  # Eicher Motors
    'HEROMOTOCO': 'HEROMOTOCO.NS', # Hero MotoCorp
    'BAJAJ-AUTO': 'BAJAJ-AUTO.NS', # Bajaj Auto
    'M&M': 'M&M.NS',              # Mahindra & Mahindra
    'INDUSINDBK': 'INDUSINDBK.NS', # IndusInd Bank
}

# Indian sector ETFs and mutual funds (NSE)
INDIAN_ETFS = {
    'NIFTYBEES': 'NIFTYBEES.NS',   # Nifty 50 ETF
    'BANKBEES': 'BANKBEES.NS',     # Nifty Bank ETF
    'ITBEES': 'ITBEES.NS',         # Nifty IT ETF
    'GOLDBEES': 'GOLDBEES.NS',     # Gold ETF
    'LIQUIDBEES': 'LIQUIDBEES.NS', # Liquid ETF
    'JUNIORBEES': 'JUNIORBEES.NS', # Nifty Next 50 ETF
    'SETFNIF50': 'SETFNIF50.NS',   # SBI Nifty 50 ETF
    'CPSEETF': 'CPSEETF.NS',       # CPSE ETF
    'MOM50': 'MOM50.NS',           # Motilal Oswal M50 ETF
}

@dataclass
class Holding:
    """Single portfolio holding"""
    ticker: str
    shares: float
    cost_basis: float  # Price per share when purchased
    purchase_date: Optional[str] = None
    
    @property
    def cost_value(self) -> float:
        return self.shares * self.cost_basis

@dataclass
class Portfolio:
    """User portfolio with holdings"""
    name: str
    holdings: List[Holding]
    cash: float = 0.0
    created_at: str = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
    
    @property
    def tickers(self) -> List[str]:
        return [h.ticker for h in self.holdings]
    
    @property
    def total_cost(self) -> float:
        return sum(h.cost_value for h in self.holdings) + self.cash
    
    def get_weights_by_cost(self) -> Dict[str, float]:
        """Get portfolio weights based on cost basis"""
        total = self.total_cost
        if total == 0:
            return {}
        weights = {h.ticker: h.cost_value / total for h in self.holdings}
        if self.cash > 0:
            weights['CASH'] = self.cash / total
        return weights

class DataManager:
    """
    Manages market data from multiple sources
    - Primary: yfinance (free, real-time)
    - Fallback: Cached data
    - Last resort: Synthetic data for development
    - Supports both US and Indian markets
    """
    
    CACHE_DIR = "data/cache"
    
    def __init__(self, market: Market = Market.MIXED):
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        self.data_source_used = None
        self.market = market
    
    def normalize_ticker(self, ticker: str) -> str:
        """
        Normalize ticker format for yfinance
        - Indian NSE: Add .NS suffix if missing
        - Indian BSE: Add .BO suffix if missing
        - US: No suffix needed
        """
        ticker = ticker.upper().strip()
        
        # Already has market suffix
        if ticker.endswith('.NS') or ticker.endswith('.BO'):
            return ticker
        
        # Check if it's a known Indian stock
        if ticker in INDIAN_BLUE_CHIPS:
            return INDIAN_BLUE_CHIPS[ticker]
        
        if ticker in INDIAN_ETFS:
            return INDIAN_ETFS[ticker]
        
        # Check if it looks like an Indian ticker (contains special chars common in Indian tickers)
        # or is in uppercase without being a known US ticker
        indian_indicators = ['BANK', 'PHARMA', 'AUTO', 'STEEL', 'CEMENT', 'INFRA']
        
        return ticker
    
    def detect_market(self, tickers: List[str]) -> Market:
        """Detect if tickers are Indian, US, or mixed"""
        indian_count = 0
        us_count = 0
        
        for ticker in tickers:
            if '.NS' in ticker or '.BO' in ticker or ticker in INDIAN_BLUE_CHIPS or ticker in INDIAN_ETFS:
                indian_count += 1
            else:
                us_count += 1
        
        if indian_count > 0 and us_count == 0:
            return Market.INDIA
        elif us_count > 0 and indian_count == 0:
            return Market.US
        else:
            return Market.MIXED
    
    def get_benchmark(self, market: Market = None) -> str:
        """Get appropriate benchmark for the market"""
        if market is None:
            market = self.market
        
        if market == Market.INDIA:
            return '^NSEI'  # Nifty 50
        else:
            return 'SPY'  # S&P 500
    
    def get_risk_free_rate(self, market: Market = None) -> float:
        """Get risk-free rate for the market (annualized)"""
        if market is None:
            market = self.market
        
        if market == Market.INDIA:
            return 0.065  # ~6.5% India 10Y govt bond yield
        else:
            return 0.045  # ~4.5% US 10Y treasury yield
    
    def fetch_data(
        self, 
        tickers: List[str], 
        start_date: str = None,
        end_date: str = None,
        period: str = "5y"
    ) -> Tuple[pd.DataFrame, DataSource]:
        """
        Fetch historical price data for tickers
        
        Args:
            tickers: List of stock symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            period: Alternative to dates (1y, 2y, 5y, 10y, max)
            
        Returns:
            DataFrame of adjusted close prices, data source used
        """
        
        # Try yfinance first
        try:
            data = self._fetch_yfinance(tickers, start_date, end_date, period)
            if data is not None and len(data) > 100:
                self._cache_data(data, tickers)
                self.data_source_used = DataSource.YFINANCE
                return data, DataSource.YFINANCE
        except Exception as e:
            print(f"yfinance failed: {e}")
        
        # Try cache
        try:
            data = self._load_cache(tickers)
            if data is not None and len(data) > 100:
                self.data_source_used = DataSource.CACHE
                return data, DataSource.CACHE
        except Exception as e:
            print(f"Cache load failed: {e}")
        
        # Last resort: synthetic
        print("⚠️ Using synthetic data - real data unavailable")
        data = self._generate_synthetic(tickers, period)
        self.data_source_used = DataSource.SYNTHETIC
        return data, DataSource.SYNTHETIC
    
    def _fetch_yfinance(
        self, 
        tickers: List[str],
        start_date: str = None,
        end_date: str = None,
        period: str = "5y"
    ) -> Optional[pd.DataFrame]:
        """Fetch from yfinance"""
        
        print(f"Fetching {len(tickers)} tickers from yfinance...")
        
        # Download data
        if start_date and end_date:
            data = yf.download(
                tickers, 
                start=start_date, 
                end=end_date,
                progress=False,
                auto_adjust=True
            )
        else:
            data = yf.download(
                tickers, 
                period=period,
                progress=False,
                auto_adjust=True
            )
        
        if data.empty:
            return None
        
        # Handle single vs multiple tickers
        if len(tickers) == 1:
            if 'Close' in data.columns:
                prices = pd.DataFrame({tickers[0]: data['Close']})
            else:
                return None
        else:
            if 'Close' in data.columns.get_level_values(0):
                prices = data['Close']
            elif isinstance(data.columns, pd.MultiIndex):
                # Try to extract Close prices
                prices = data.xs('Close', axis=1, level=0) if 'Close' in data.columns.get_level_values(0) else None
            else:
                prices = data
        
        if prices is None or prices.empty:
            return None
        
        # Drop tickers with too much missing data
        valid_cols = prices.columns[prices.notna().sum() > len(prices) * 0.8]
        prices = prices[valid_cols]
        
        # Forward fill then drop remaining NAs
        prices = prices.ffill().dropna()
        
        print(f"✓ Downloaded {len(prices)} days for {len(prices.columns)} tickers")
        return prices
    
    def _cache_data(self, data: pd.DataFrame, tickers: List[str]):
        """Cache data for offline use"""
        cache_file = os.path.join(self.CACHE_DIR, "price_cache.csv")
        data.to_csv(cache_file)
        
        meta_file = os.path.join(self.CACHE_DIR, "cache_meta.json")
        meta = {
            'tickers': list(data.columns),
            'start': str(data.index[0]),
            'end': str(data.index[-1]),
            'cached_at': datetime.now().isoformat()
        }
        with open(meta_file, 'w') as f:
            json.dump(meta, f, indent=2)
    
    def _load_cache(self, tickers: List[str]) -> Optional[pd.DataFrame]:
        """Load cached data"""
        cache_file = os.path.join(self.CACHE_DIR, "price_cache.csv")
        if not os.path.exists(cache_file):
            return None
        
        data = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        
        # Check if we have the tickers we need
        available = set(data.columns) & set(tickers)
        if len(available) < len(tickers) * 0.5:
            return None
        
        return data[[t for t in tickers if t in data.columns]]
    
    def _generate_synthetic(
        self, 
        tickers: List[str], 
        period: str = "5y"
    ) -> pd.DataFrame:
        """Generate synthetic but realistic data"""
        
        # Map period to days
        period_days = {'1y': 252, '2y': 504, '5y': 1260, '10y': 2520, 'max': 2520}
        days = period_days.get(period, 1260)
        
        # Realistic parameters for different asset classes (annual return, annual volatility)
        params = {
            # US Large Cap
            'SPY': (0.10, 0.15), 'VOO': (0.10, 0.15), 'IVV': (0.10, 0.15),
            # Tech
            'QQQ': (0.12, 0.20), 'AAPL': (0.15, 0.25), 'MSFT': (0.14, 0.24),
            'GOOGL': (0.13, 0.26), 'AMZN': (0.14, 0.28), 'META': (0.12, 0.35),
            'NVDA': (0.25, 0.45), 'TSLA': (0.20, 0.55),
            # Bonds
            'BND': (0.03, 0.05), 'AGG': (0.03, 0.05), 'TLT': (0.04, 0.15),
            'IEF': (0.03, 0.08), 'SHY': (0.02, 0.02),
            # International
            'VEA': (0.06, 0.16), 'EFA': (0.06, 0.16), 'VWO': (0.07, 0.22),
            'EEM': (0.07, 0.24),
            # Gold/Commodities  
            'GLD': (0.05, 0.15), 'IAU': (0.05, 0.15), 'SLV': (0.04, 0.25),
            'USO': (0.02, 0.35), 'DBC': (0.03, 0.18),
            # REITs
            'VNQ': (0.08, 0.20), 'IYR': (0.08, 0.20),
            # Small Cap
            'IWM': (0.09, 0.22), 'VB': (0.09, 0.20),
            # Sector
            'XLF': (0.08, 0.22), 'XLE': (0.06, 0.28), 'XLK': (0.12, 0.22),
            'XLV': (0.09, 0.15), 'XLU': (0.07, 0.14),
            
            # ========== INDIAN STOCKS ==========
            # Large Cap - Nifty 50 constituents (historical avg returns and volatility)
            'RELIANCE.NS': (0.18, 0.32), 'TCS.NS': (0.16, 0.26), 
            'HDFCBANK.NS': (0.15, 0.28), 'INFY.NS': (0.17, 0.28),
            'ICICIBANK.NS': (0.16, 0.32), 'HINDUNILVR.NS': (0.14, 0.22),
            'ITC.NS': (0.12, 0.24), 'BHARTIARTL.NS': (0.15, 0.30),
            'SBIN.NS': (0.14, 0.35), 'LT.NS': (0.15, 0.30),
            'BAJFINANCE.NS': (0.22, 0.40), 'KOTAKBANK.NS': (0.16, 0.28),
            'AXISBANK.NS': (0.14, 0.34), 'ASIANPAINT.NS': (0.18, 0.28),
            'MARUTI.NS': (0.14, 0.30), 'TATAMOTORS.NS': (0.18, 0.45),
            'SUNPHARMA.NS': (0.15, 0.30), 'TITAN.NS': (0.20, 0.32),
            'WIPRO.NS': (0.12, 0.28), 'HCLTECH.NS': (0.16, 0.28),
            
            # Adani Group (high volatility)
            'ADANIENT.NS': (0.35, 0.65), 'ADANIPORTS.NS': (0.20, 0.45),
            'ADANIGREEN.NS': (0.30, 0.60), 'ADANIPOWER.NS': (0.25, 0.55),
            
            # PSU Banks (higher volatility)
            'BANKBARODA.NS': (0.12, 0.40), 'PNB.NS': (0.10, 0.42),
            'CANBK.NS': (0.11, 0.44), 'UNIONBANK.NS': (0.12, 0.45),
            
            # IT Sector
            'TECHM.NS': (0.14, 0.32), 'LTIM.NS': (0.16, 0.30),
            'MPHASIS.NS': (0.15, 0.32), 'COFORGE.NS': (0.18, 0.35),
            
            # Pharma
            'DRREDDY.NS': (0.14, 0.28), 'CIPLA.NS': (0.13, 0.28),
            'DIVISLAB.NS': (0.16, 0.32), 'BIOCON.NS': (0.12, 0.38),
            
            # Auto
            'HEROMOTOCO.NS': (0.10, 0.28), 'BAJAJ-AUTO.NS': (0.12, 0.26),
            'EICHERMOT.NS': (0.15, 0.30), 'M&M.NS': (0.14, 0.32),
            'TVSMOTOR.NS': (0.16, 0.32), 'ASHOKLEY.NS': (0.14, 0.38),
            
            # FMCG
            'NESTLEIND.NS': (0.14, 0.20), 'BRITANNIA.NS': (0.15, 0.24),
            'DABUR.NS': (0.12, 0.22), 'MARICO.NS': (0.13, 0.24),
            'COLPAL.NS': (0.11, 0.20), 'GODREJCP.NS': (0.12, 0.26),
            
            # Metals
            'TATASTEEL.NS': (0.12, 0.40), 'JSWSTEEL.NS': (0.14, 0.42),
            'HINDALCO.NS': (0.13, 0.38), 'VEDL.NS': (0.15, 0.45),
            'NMDC.NS': (0.10, 0.35), 'COALINDIA.NS': (0.10, 0.32),
            
            # Energy/Utilities
            'NTPC.NS': (0.10, 0.26), 'POWERGRID.NS': (0.11, 0.24),
            'ONGC.NS': (0.08, 0.30), 'BPCL.NS': (0.09, 0.32),
            'IOC.NS': (0.08, 0.30), 'GAIL.NS': (0.10, 0.32),
            
            # Cement
            'ULTRACEMCO.NS': (0.14, 0.28), 'SHREECEM.NS': (0.13, 0.30),
            'AMBUJACEM.NS': (0.12, 0.28), 'ACC.NS': (0.11, 0.28),
            
            # Real Estate
            'DLF.NS': (0.15, 0.45), 'GODREJPROP.NS': (0.18, 0.42),
            'OBEROIRLTY.NS': (0.16, 0.40), 'PRESTIGE.NS': (0.17, 0.38),
            
            # Indian ETFs
            'NIFTYBEES.NS': (0.12, 0.18), 'BANKBEES.NS': (0.13, 0.24),
            'ITBEES.NS': (0.14, 0.22), 'GOLDBEES.NS': (0.08, 0.14),
            'JUNIORBEES.NS': (0.14, 0.22), 'CPSEETF.NS': (0.10, 0.25),
            
            # Indian Indices (for reference)
            '^NSEI': (0.12, 0.18),   # Nifty 50
            '^BSESN': (0.12, 0.18),  # Sensex
            '^NSEBANK': (0.13, 0.26), # Nifty Bank
            '^CNXIT': (0.15, 0.24),   # Nifty IT
        }
        
        # Default parameters for unknown tickers
        default_params = (0.08, 0.25)
        
        np.random.seed(42)
        
        # Generate dates
        end_date = datetime.now()
        dates = pd.bdate_range(end=end_date, periods=days)
        
        # Generate correlated returns
        n_assets = len(tickers)
        
        # Create correlation structure
        # Market factor + idiosyncratic
        market_factor = np.random.normal(0.0004, 0.01, days)  # Daily market return
        indian_market_factor = np.random.normal(0.0005, 0.012, days)  # Indian market (slightly higher vol)
        
        prices_dict = {}
        for ticker in tickers:
            # Normalize ticker for lookup
            lookup_ticker = ticker.upper()
            ann_ret, ann_vol = params.get(lookup_ticker, default_params)
            daily_ret = ann_ret / 252
            daily_vol = ann_vol / np.sqrt(252)
            
            # Determine if Indian or US stock
            is_indian = '.NS' in ticker or '.BO' in ticker or ticker.startswith('^N') or ticker.startswith('^BSE')
            
            # Use appropriate market factor
            mkt_factor = indian_market_factor if is_indian else market_factor
            
            # Determine beta (correlation to market)
            if lookup_ticker in ['BND', 'AGG', 'TLT', 'IEF', 'SHY']:
                beta = -0.2  # Negative correlation for bonds
            elif lookup_ticker in ['GLD', 'IAU', 'GOLDBEES.NS']:
                beta = 0.1  # Low correlation for gold
            elif lookup_ticker in ['NVDA', 'TSLA', 'META', 'ADANIENT.NS', 'ADANIGREEN.NS', 'BAJFINANCE.NS']:
                beta = 1.5  # High beta stocks
            elif 'BANK' in lookup_ticker or lookup_ticker.endswith('BANK.NS'):
                beta = 1.2  # Banking stocks higher beta
            else:
                beta = 1.0  # Market beta
            
            # Generate returns: market component + idiosyncratic
            idio_vol = daily_vol * 0.6
            market_component = beta * mkt_factor
            idio_component = np.random.normal(daily_ret * 0.4, idio_vol, days)
            
            returns = market_component + idio_component + daily_ret * 0.6
            
            # Convert to prices (starting at 100)
            prices = 100 * np.exp(np.cumsum(returns))
            prices_dict[ticker] = prices
        
        return pd.DataFrame(prices_dict, index=dates)
    
    def get_current_prices(self, tickers: List[str]) -> Dict[str, float]:
        """Get current prices for tickers"""
        try:
            data = yf.download(tickers, period='1d', progress=False)
            if len(tickers) == 1:
                return {tickers[0]: float(data['Close'].iloc[-1])}
            else:
                return {t: float(data['Close'][t].iloc[-1]) for t in tickers if t in data['Close'].columns}
        except:
            # Return synthetic current prices
            return {t: 100.0 for t in tickers}
    
    def validate_tickers(self, tickers: List[str]) -> Dict[str, bool]:
        """Validate if tickers are real"""
        results = {}
        for ticker in tickers:
            try:
                info = yf.Ticker(ticker).info
                results[ticker] = 'regularMarketPrice' in info or 'previousClose' in info
            except:
                results[ticker] = False
        return results


class InvalidPortfolioName(ValueError):
    pass


class PortfolioManager:
    """
    Manage user portfolios
    """
    
    PORTFOLIO_DIR = "data/portfolios"
    MAX_NAME_LENGTH = 100
    
    def __init__(self):
        os.makedirs(self.PORTFOLIO_DIR, exist_ok=True)
    
    def _portfolio_path(self, name: str) -> str:
        """Resolve a portfolio name to a path inside PORTFOLIO_DIR.

        The name reaches this from user input in the dashboard, so it is
        resolved and then checked for containment rather than filtered as a
        string. Without this, a name of "../../anything" writes, reads, or
        deletes outside the portfolio directory.
        """
        if not isinstance(name, str) or not name.strip():
            raise InvalidPortfolioName("A portfolio name is required")
        if len(name) > self.MAX_NAME_LENGTH:
            raise InvalidPortfolioName(
                f"Portfolio names must be {self.MAX_NAME_LENGTH} characters or fewer"
            )
        if chr(0) in name:
            raise InvalidPortfolioName("Portfolio name contains a null byte")
        if os.path.sep in name or (os.path.altsep and os.path.altsep in name):
            raise InvalidPortfolioName(
                f"Portfolio names may not contain path separators: {name!r}"
            )
        if os.path.pardir in name.split():
            raise InvalidPortfolioName(f"Invalid portfolio name: {name!r}")
        
        root = os.path.abspath(self.PORTFOLIO_DIR)
        candidate = os.path.abspath(os.path.join(root, f"{name}.json"))
        
        if os.path.dirname(candidate) != root:
            raise InvalidPortfolioName(
                f"{name!r} resolves outside the portfolio directory"
            )
        
        return candidate
    
    def create_portfolio(
        self,
        name: str,
        holdings: List[Dict],
        cash: float = 0
    ) -> Portfolio:
        """
        Create a new portfolio
        
        Args:
            name: Portfolio name
            holdings: List of dicts with ticker, shares, cost_basis
            cash: Cash balance
            
        Returns:
            Portfolio object
        """
        holding_objects = [
            Holding(
                ticker=h['ticker'].upper(),
                shares=float(h['shares']),
                cost_basis=float(h['cost_basis']),
                purchase_date=h.get('purchase_date')
            )
            for h in holdings
        ]
        
        portfolio = Portfolio(
            name=name,
            holdings=holding_objects,
            cash=cash
        )
        
        self.save_portfolio(portfolio)
        return portfolio
    
    def save_portfolio(self, portfolio: Portfolio):
        """Save portfolio to disk"""
        filepath = self._portfolio_path(portfolio.name)
        
        data = {
            'name': portfolio.name,
            'holdings': [asdict(h) for h in portfolio.holdings],
            'cash': portfolio.cash,
            'created_at': portfolio.created_at
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_portfolio(self, name: str) -> Optional[Portfolio]:
        """Load portfolio from disk"""
        filepath = self._portfolio_path(name)
        
        if not os.path.exists(filepath):
            return None
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        holdings = [Holding(**h) for h in data['holdings']]
        return Portfolio(
            name=data['name'],
            holdings=holdings,
            cash=data['cash'],
            created_at=data.get('created_at')
        )
    
    def list_portfolios(self) -> List[str]:
        """List all saved portfolios"""
        files = os.listdir(self.PORTFOLIO_DIR)
        return [f.replace('.json', '') for f in files if f.endswith('.json')]
    
    def delete_portfolio(self, name: str):
        """Delete a portfolio"""
        filepath = self._portfolio_path(name)
        if os.path.exists(filepath):
            os.remove(filepath)
    
    def calculate_current_value(
        self, 
        portfolio: Portfolio,
        current_prices: Dict[str, float]
    ) -> Dict:
        """Calculate current portfolio value and P&L"""
        
        holdings_value = []
        total_current = portfolio.cash
        total_cost = portfolio.cash
        
        for holding in portfolio.holdings:
            current_price = current_prices.get(holding.ticker, holding.cost_basis)
            current_value = holding.shares * current_price
            cost_value = holding.cost_value
            pnl = current_value - cost_value
            pnl_pct = (pnl / cost_value * 100) if cost_value > 0 else 0
            
            holdings_value.append({
                'ticker': holding.ticker,
                'shares': holding.shares,
                'cost_basis': holding.cost_basis,
                'current_price': current_price,
                'cost_value': cost_value,
                'current_value': current_value,
                'pnl': pnl,
                'pnl_pct': pnl_pct,
                'weight': 0  # Will be calculated after
            })
            
            total_current += current_value
            total_cost += cost_value
        
        # Calculate weights
        for h in holdings_value:
            h['weight'] = h['current_value'] / total_current if total_current > 0 else 0
        
        return {
            'holdings': holdings_value,
            'total_cost': total_cost,
            'total_current': total_current,
            'total_pnl': total_current - total_cost,
            'total_pnl_pct': ((total_current - total_cost) / total_cost * 100) if total_cost > 0 else 0,
            'cash': portfolio.cash,
            'cash_weight': portfolio.cash / total_current if total_current > 0 else 0
        }


# Example portfolios for quick start
EXAMPLE_PORTFOLIOS = {
    'aggressive_growth': {
        'name': 'Aggressive Growth',
        'market': 'US',
        'holdings': [
            {'ticker': 'QQQ', 'shares': 50, 'cost_basis': 380},
            {'ticker': 'NVDA', 'shares': 30, 'cost_basis': 450},
            {'ticker': 'TSLA', 'shares': 25, 'cost_basis': 250},
            {'ticker': 'AMZN', 'shares': 20, 'cost_basis': 175},
            {'ticker': 'META', 'shares': 15, 'cost_basis': 480},
        ],
        'cash': 5000
    },
    'balanced': {
        'name': 'Balanced Portfolio',
        'market': 'US',
        'holdings': [
            {'ticker': 'SPY', 'shares': 100, 'cost_basis': 450},
            {'ticker': 'BND', 'shares': 150, 'cost_basis': 72},
            {'ticker': 'VEA', 'shares': 80, 'cost_basis': 48},
            {'ticker': 'GLD', 'shares': 30, 'cost_basis': 185},
            {'ticker': 'VNQ', 'shares': 40, 'cost_basis': 90},
        ],
        'cash': 10000
    },
    'conservative': {
        'name': 'Conservative Income',
        'market': 'US',
        'holdings': [
            {'ticker': 'BND', 'shares': 300, 'cost_basis': 72},
            {'ticker': 'TLT', 'shares': 100, 'cost_basis': 95},
            {'ticker': 'SPY', 'shares': 50, 'cost_basis': 450},
            {'ticker': 'VNQ', 'shares': 50, 'cost_basis': 90},
        ],
        'cash': 20000
    },
    'tech_focused': {
        'name': 'Tech Focused',
        'market': 'US',
        'holdings': [
            {'ticker': 'AAPL', 'shares': 100, 'cost_basis': 175},
            {'ticker': 'MSFT', 'shares': 50, 'cost_basis': 380},
            {'ticker': 'GOOGL', 'shares': 40, 'cost_basis': 140},
            {'ticker': 'NVDA', 'shares': 25, 'cost_basis': 450},
            {'ticker': 'QQQ', 'shares': 30, 'cost_basis': 380},
        ],
        'cash': 5000
    },
    # ========== INDIAN PORTFOLIOS ==========
    'india_bluechip': {
        'name': 'India Blue Chip',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'RELIANCE.NS', 'shares': 50, 'cost_basis': 2500},
            {'ticker': 'TCS.NS', 'shares': 30, 'cost_basis': 3800},
            {'ticker': 'HDFCBANK.NS', 'shares': 100, 'cost_basis': 1600},
            {'ticker': 'INFY.NS', 'shares': 80, 'cost_basis': 1500},
            {'ticker': 'ICICIBANK.NS', 'shares': 150, 'cost_basis': 1000},
        ],
        'cash': 100000
    },
    'india_diversified': {
        'name': 'India Diversified',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'NIFTYBEES.NS', 'shares': 500, 'cost_basis': 250},  # Nifty ETF
            {'ticker': 'BANKBEES.NS', 'shares': 200, 'cost_basis': 450},   # Banking ETF
            {'ticker': 'GOLDBEES.NS', 'shares': 100, 'cost_basis': 55},    # Gold ETF
            {'ticker': 'HDFCBANK.NS', 'shares': 50, 'cost_basis': 1600},
            {'ticker': 'ITC.NS', 'shares': 200, 'cost_basis': 450},
            {'ticker': 'LT.NS', 'shares': 30, 'cost_basis': 3500},
        ],
        'cash': 150000
    },
    'india_it_pharma': {
        'name': 'India IT & Pharma',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'TCS.NS', 'shares': 40, 'cost_basis': 3800},
            {'ticker': 'INFY.NS', 'shares': 100, 'cost_basis': 1500},
            {'ticker': 'WIPRO.NS', 'shares': 150, 'cost_basis': 450},
            {'ticker': 'HCLTECH.NS', 'shares': 80, 'cost_basis': 1600},
            {'ticker': 'SUNPHARMA.NS', 'shares': 60, 'cost_basis': 1700},
            {'ticker': 'DRREDDY.NS', 'shares': 20, 'cost_basis': 6200},
            {'ticker': 'CIPLA.NS', 'shares': 50, 'cost_basis': 1500},
        ],
        'cash': 75000
    },
    'india_growth': {
        'name': 'India High Growth',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'BAJFINANCE.NS', 'shares': 20, 'cost_basis': 7000},
            {'ticker': 'TITAN.NS', 'shares': 40, 'cost_basis': 3500},
            {'ticker': 'ASIANPAINT.NS', 'shares': 30, 'cost_basis': 3200},
            {'ticker': 'TATAMOTORS.NS', 'shares': 100, 'cost_basis': 900},
            {'ticker': 'M&M.NS', 'shares': 50, 'cost_basis': 2800},
            {'ticker': 'ADANIENT.NS', 'shares': 25, 'cost_basis': 2400},
        ],
        'cash': 50000
    },
    'india_banking': {
        'name': 'India Banking & Finance',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'HDFCBANK.NS', 'shares': 100, 'cost_basis': 1600},
            {'ticker': 'ICICIBANK.NS', 'shares': 150, 'cost_basis': 1000},
            {'ticker': 'KOTAKBANK.NS', 'shares': 50, 'cost_basis': 1800},
            {'ticker': 'AXISBANK.NS', 'shares': 100, 'cost_basis': 1100},
            {'ticker': 'SBIN.NS', 'shares': 200, 'cost_basis': 650},
            {'ticker': 'BAJFINANCE.NS', 'shares': 15, 'cost_basis': 7000},
            {'ticker': 'INDUSINDBK.NS', 'shares': 50, 'cost_basis': 1500},
        ],
        'cash': 100000
    },
    'india_psu': {
        'name': 'India PSU & Dividend',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'COALINDIA.NS', 'shares': 200, 'cost_basis': 450},
            {'ticker': 'ONGC.NS', 'shares': 300, 'cost_basis': 280},
            {'ticker': 'NTPC.NS', 'shares': 250, 'cost_basis': 380},
            {'ticker': 'POWERGRID.NS', 'shares': 200, 'cost_basis': 320},
            {'ticker': 'ITC.NS', 'shares': 300, 'cost_basis': 450},
            {'ticker': 'SBIN.NS', 'shares': 150, 'cost_basis': 650},
        ],
        'cash': 200000
    },
    'india_smallcap': {
        'name': 'India Small/Mid Cap',
        'market': 'INDIA',
        'currency': 'INR',
        'holdings': [
            {'ticker': 'TATAELXSI.NS', 'shares': 15, 'cost_basis': 8500},
            {'ticker': 'PERSISTENT.NS', 'shares': 20, 'cost_basis': 5500},
            {'ticker': 'COFORGE.NS', 'shares': 15, 'cost_basis': 6000},
            {'ticker': 'POLYCAB.NS', 'shares': 20, 'cost_basis': 6500},
            {'ticker': 'ATUL.NS', 'shares': 10, 'cost_basis': 7500},
            {'ticker': 'ASTRAL.NS', 'shares': 30, 'cost_basis': 2200},
        ],
        'cash': 100000
    },
    # ========== MIXED GLOBAL PORTFOLIO ==========
    'global_diversified': {
        'name': 'Global Diversified',
        'market': 'MIXED',
        'holdings': [
            # US exposure
            {'ticker': 'SPY', 'shares': 50, 'cost_basis': 450},
            {'ticker': 'QQQ', 'shares': 25, 'cost_basis': 380},
            {'ticker': 'GLD', 'shares': 20, 'cost_basis': 185},
            # India exposure
            {'ticker': 'NIFTYBEES.NS', 'shares': 300, 'cost_basis': 250},
            {'ticker': 'HDFCBANK.NS', 'shares': 50, 'cost_basis': 1600},
            {'ticker': 'TCS.NS', 'shares': 20, 'cost_basis': 3800},
        ],
        'cash': 50000
    }
}


if __name__ == "__main__":
    print("=" * 60)
    print("DATA MANAGER v2.0 TEST")
    print("=" * 60)
    
    # Test data fetching
    dm = DataManager()
    tickers = ['SPY', 'QQQ', 'BND', 'GLD']
    
    print("\n1. Fetching market data...")
    prices, source = dm.fetch_data(tickers, period='2y')
    print(f"   Source: {source.value}")
    print(f"   Shape: {prices.shape}")
    print(f"   Date range: {prices.index[0]} to {prices.index[-1]}")
    
    # Test portfolio manager
    pm = PortfolioManager()
    
    print("\n2. Creating sample portfolio...")
    portfolio = pm.create_portfolio(
        name="test_portfolio",
        holdings=[
            {'ticker': 'SPY', 'shares': 100, 'cost_basis': 400},
            {'ticker': 'QQQ', 'shares': 50, 'cost_basis': 350},
            {'ticker': 'BND', 'shares': 200, 'cost_basis': 75},
        ],
        cash=10000
    )
    
    print(f"   Portfolio: {portfolio.name}")
    print(f"   Total cost: ${portfolio.total_cost:,.2f}")
    print(f"   Weights by cost: {portfolio.get_weights_by_cost()}")
    
    # Test current value
    print("\n3. Calculating current value...")
    current_prices = dm.get_current_prices(portfolio.tickers)
    valuation = pm.calculate_current_value(portfolio, current_prices)
    
    print(f"   Current value: ${valuation['total_current']:,.2f}")
    print(f"   Total P&L: ${valuation['total_pnl']:,.2f} ({valuation['total_pnl_pct']:.2f}%)")
    
    print("\n" + "=" * 60)
    print("✓ DATA MANAGER v2.0 READY")
    print("=" * 60)
