import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta


class HistoricalCrisis(Enum):
    DOTCOM_CRASH = "dotcom_crash"
    GFC_2008 = "gfc_2008"
    FLASH_CRASH_2010 = "flash_crash_2010"
    CHINA_DEVALUE_2015 = "china_2015"
    COVID_CRASH = "covid_crash"
    VOLMAGEDDON = "volmageddon"
    TAPER_TANTRUM = "taper_tantrum"
    
    INDIA_DEMONETIZATION = "india_demonetization"
    INDIA_COVID = "india_covid"
    INDIA_IL_FS_CRISIS = "india_ilfs"
    INDIA_NIFTY_2008 = "india_2008"
    INDIA_RUPEE_CRISIS_2013 = "india_rupee_2013"
    INDIA_ADANI_CRISIS = "india_adani_2023"


@dataclass
class ScenarioResult:
    scenario_name: str
    portfolio_return: float
    portfolio_volatility: float
    max_drawdown: float
    var_95: float
    recovery_days: Optional[int]
    asset_returns: Dict[str, float]
    description: str


@dataclass
class StressTestResult:
    portfolio_weights: np.ndarray
    assets: List[str]
    scenarios: Dict[str, ScenarioResult]
    worst_case: str
    best_case: str
    average_drawdown: float


class ScenarioEngine:
    HISTORICAL_CRISES = {
        HistoricalCrisis.DOTCOM_CRASH: {
            'name': 'Dot-Com Crash (2000-2002)',
            'description': '78% tech decline, 49% S&P decline over 2.5 years',
            'duration_months': 30,
            'asset_shocks': {
                'SPY': -0.49, 'VOO': -0.49, 'IVV': -0.49,
                'QQQ': -0.78, 'AAPL': -0.80, 'MSFT': -0.65,
                'GOOGL': -0.30, 'AMZN': -0.94, 'META': -0.50,
                'NVDA': -0.90, 'TSLA': -0.80,
                'BND': 0.25, 'AGG': 0.25, 'TLT': 0.35, 'IEF': 0.20,
                'GLD': 0.15, 'IAU': 0.15,
                'VEA': -0.40, 'EFA': -0.40, 'VWO': -0.35, 'EEM': -0.35,
                'VNQ': 0.05, 'IYR': 0.05,
            },
            'volatility_multiplier': 1.5
        },
        HistoricalCrisis.GFC_2008: {
            'name': 'Global Financial Crisis (2008)',
            'description': '56% S&P decline, Lehman collapse, credit freeze',
            'duration_months': 17,
            'asset_shocks': {
                'SPY': -0.56, 'VOO': -0.56, 'IVV': -0.56,
                'QQQ': -0.50, 'AAPL': -0.57, 'MSFT': -0.45,
                'GOOGL': -0.56, 'AMZN': -0.45, 'META': -0.50,
                'NVDA': -0.75, 'TSLA': -0.80,
                'BND': 0.05, 'AGG': 0.05, 'TLT': 0.33, 'IEF': 0.15,
                'GLD': 0.05, 'IAU': 0.05,
                'VEA': -0.58, 'EFA': -0.58, 'VWO': -0.60, 'EEM': -0.60,
                'VNQ': -0.68, 'IYR': -0.68,
                'XLF': -0.80,
            },
            'volatility_multiplier': 3.0
        },
        HistoricalCrisis.FLASH_CRASH_2010: {
            'name': 'Flash Crash (May 6, 2010)',
            'description': '9% intraday drop, recovered same day',
            'duration_months': 0.03,
            'asset_shocks': {
                'SPY': -0.09, 'VOO': -0.09, 'IVV': -0.09,
                'QQQ': -0.08, 'AAPL': -0.08, 'MSFT': -0.08,
                'BND': 0.01, 'TLT': 0.02,
                'GLD': 0.01,
            },
            'volatility_multiplier': 5.0
        },
        HistoricalCrisis.COVID_CRASH: {
            'name': 'COVID-19 Crash (Feb-Mar 2020)',
            'description': '34% decline in 23 trading days, fastest bear market ever',
            'duration_months': 1.1,
            'asset_shocks': {
                'SPY': -0.34, 'VOO': -0.34, 'IVV': -0.34,
                'QQQ': -0.28, 'AAPL': -0.30, 'MSFT': -0.25,
                'GOOGL': -0.30, 'AMZN': -0.15, 'META': -0.35,
                'NVDA': -0.30, 'TSLA': -0.60,
                'BND': -0.02, 'AGG': -0.02, 'TLT': 0.15, 'IEF': 0.08,
                'GLD': 0.03, 'IAU': 0.03,
                'VEA': -0.35, 'EFA': -0.35, 'VWO': -0.32, 'EEM': -0.32,
                'USO': -0.70,
                'VNQ': -0.40, 'IYR': -0.40,
            },
            'volatility_multiplier': 4.0
        },
        HistoricalCrisis.VOLMAGEDDON: {
            'name': 'Volmageddon (Feb 2018)',
            'description': 'VIX spike from 10 to 50, short-vol products blown up',
            'duration_months': 0.3,
            'asset_shocks': {
                'SPY': -0.10, 'VOO': -0.10, 'IVV': -0.10,
                'QQQ': -0.10, 'AAPL': -0.08, 'MSFT': -0.09,
                'BND': -0.01, 'TLT': 0.02,
                'GLD': -0.02,
            },
            'volatility_multiplier': 4.0
        },
        HistoricalCrisis.TAPER_TANTRUM: {
            'name': 'Taper Tantrum (2013)',
            'description': 'Bond selloff on Fed taper announcement',
            'duration_months': 4,
            'asset_shocks': {
                'SPY': 0.05, 'VOO': 0.05, 'IVV': 0.05,
                'QQQ': 0.07,
                'BND': -0.05, 'AGG': -0.05, 'TLT': -0.15, 'IEF': -0.08,
                'GLD': -0.25, 'IAU': -0.25,
                'VWO': -0.15, 'EEM': -0.15,
            },
            'volatility_multiplier': 1.5
        },
        HistoricalCrisis.CHINA_DEVALUE_2015: {
            'name': 'China Devaluation (Aug 2015)',
            'description': 'Yuan devaluation sparked global selloff',
            'duration_months': 2,
            'asset_shocks': {
                'SPY': -0.12, 'VOO': -0.12, 'IVV': -0.12,
                'QQQ': -0.12, 'AAPL': -0.18, 'MSFT': -0.10,
                'BND': 0.02, 'TLT': 0.05,
                'GLD': 0.05,
                'VWO': -0.20, 'EEM': -0.22,
                'VEA': -0.15, 'EFA': -0.15,
            },
            'volatility_multiplier': 2.0
        },
        
        HistoricalCrisis.INDIA_DEMONETIZATION: {
            'name': 'India Demonetization (Nov 2016)',
            'description': 'PM Modi announced ban on Rs 500/1000 notes, 86% currency invalidated',
            'duration_months': 3,
            'asset_shocks': {
                'NIFTYBEES.NS': -0.08, '^NSEI': -0.08, '^BSESN': -0.08,
                'HDFCBANK.NS': -0.12, 'ICICIBANK.NS': -0.15, 'AXISBANK.NS': -0.18,
                'SBIN.NS': -0.10, 'KOTAKBANK.NS': -0.08, 'INDUSINDBK.NS': -0.16,
                'DLF.NS': -0.25, 'GODREJPROP.NS': -0.20, 'OBEROIRLTY.NS': -0.22,
                'TITAN.NS': -0.12, 'ITC.NS': -0.08,
                'TCS.NS': 0.02, 'INFY.NS': 0.01, 'WIPRO.NS': 0.0,
                'HINDUNILVR.NS': -0.03, 'NESTLEIND.NS': -0.02,
                'GOLDBEES.NS': 0.08,
            },
            'volatility_multiplier': 2.5
        },
        HistoricalCrisis.INDIA_COVID: {
            'name': 'India COVID Crash (Mar 2020)',
            'description': 'Nifty crashed 38% in 6 weeks, nationwide lockdown announced',
            'duration_months': 1.5,
            'asset_shocks': {
                'NIFTYBEES.NS': -0.38, '^NSEI': -0.38, '^BSESN': -0.38,
                'BANKBEES.NS': -0.45, 'ITBEES.NS': -0.30,
                'RELIANCE.NS': -0.35, 'TCS.NS': -0.28, 'HDFCBANK.NS': -0.40,
                'INFY.NS': -0.25, 'ICICIBANK.NS': -0.45, 'SBIN.NS': -0.48,
                'AXISBANK.NS': -0.50, 'INDUSINDBK.NS': -0.55, 'KOTAKBANK.NS': -0.35,
                'TATAMOTORS.NS': -0.55, 'MARUTI.NS': -0.35, 'M&M.NS': -0.40,
                'INDIGO.NS': -0.50, 'IRCTC.NS': -0.40,
                'SUNPHARMA.NS': -0.10, 'DRREDDY.NS': -0.08, 'CIPLA.NS': -0.05,
                'WIPRO.NS': -0.20, 'HCLTECH.NS': -0.22,
                'GOLDBEES.NS': 0.15,
            },
            'volatility_multiplier': 5.0
        },
        HistoricalCrisis.INDIA_IL_FS_CRISIS: {
            'name': 'IL&FS Crisis (Sep 2018)',
            'description': 'IL&FS default triggered NBFC liquidity crisis',
            'duration_months': 6,
            'asset_shocks': {
                'NIFTYBEES.NS': -0.12, '^NSEI': -0.12,
                'BAJFINANCE.NS': -0.35, 'CHOLAFIN.NS': -0.40,
                'PNBHOUSING.NS': -0.55, 'DHFL.NS': -0.90,
                'IBULHSGFIN.NS': -0.60,
                'HDFCBANK.NS': -0.08, 'ICICIBANK.NS': -0.18, 'AXISBANK.NS': -0.20,
                'YESBANK.NS': -0.45,
                'DLF.NS': -0.25, 'GODREJPROP.NS': -0.18,
                'TCS.NS': 0.0, 'INFY.NS': 0.02,
                'RELIANCE.NS': 0.05, 'HINDUNILVR.NS': 0.03,
            },
            'volatility_multiplier': 2.5
        },
        HistoricalCrisis.INDIA_NIFTY_2008: {
            'name': 'India GFC Impact (2008)',
            'description': 'Nifty crashed 60% from Jan 2008 peak to Oct 2008 bottom',
            'duration_months': 12,
            'asset_shocks': {
                'NIFTYBEES.NS': -0.60, '^NSEI': -0.60, '^BSESN': -0.60,
                'RELIANCE.NS': -0.65, 'TCS.NS': -0.45, 'INFY.NS': -0.48,
                'HDFCBANK.NS': -0.55, 'ICICIBANK.NS': -0.75,
                'TATASTEEL.NS': -0.80, 'JSWSTEEL.NS': -0.78, 'HINDALCO.NS': -0.75,
                'LT.NS': -0.70, 'DLF.NS': -0.85,
                'SBIN.NS': -0.65, 'AXISBANK.NS': -0.70,
                'TATAMOTORS.NS': -0.75, 'MARUTI.NS': -0.55,
                'WIPRO.NS': -0.40, 'HCLTECH.NS': -0.45,
                'HINDUNILVR.NS': -0.25, 'ITC.NS': -0.35,
                'GOLDBEES.NS': 0.20,
            },
            'volatility_multiplier': 4.0
        },
        HistoricalCrisis.INDIA_RUPEE_CRISIS_2013: {
            'name': 'Rupee Crisis (Aug 2013)',
            'description': 'Rupee crashed to 68/$ (25% depreciation), taper tantrum impact',
            'duration_months': 4,
            'asset_shocks': {
                'NIFTYBEES.NS': -0.15, '^NSEI': -0.15,
                'TCS.NS': 0.10, 'INFY.NS': 0.08, 'WIPRO.NS': 0.06, 'HCLTECH.NS': 0.07,
                'ONGC.NS': -0.20, 'BPCL.NS': -0.25, 'IOC.NS': -0.22,
                'HDFCBANK.NS': -0.12, 'ICICIBANK.NS': -0.18, 'SBIN.NS': -0.20,
                'TATAMOTORS.NS': -0.18, 'MARUTI.NS': -0.15,
                'SUNPHARMA.NS': 0.05, 'DRREDDY.NS': 0.08,
                'GOLDBEES.NS': 0.25,
            },
            'volatility_multiplier': 2.5
        },
        HistoricalCrisis.INDIA_ADANI_CRISIS: {
            'name': 'Adani Crisis (Jan 2023)',
            'description': 'Hindenburg report wiped $150B from Adani group',
            'duration_months': 2,
            'asset_shocks': {
                'ADANIENT.NS': -0.60, 'ADANIPORTS.NS': -0.35,
                'ADANIPOWER.NS': -0.45, 'ADANIGREEN.NS': -0.55,
                'SBIN.NS': -0.08, 'PNB.NS': -0.10, 'BANKBARODA.NS': -0.08,
                'NIFTYBEES.NS': -0.03, '^NSEI': -0.03,
                'RELIANCE.NS': 0.02, 'TCS.NS': 0.01, 'HDFCBANK.NS': 0.02,
                'NTPC.NS': 0.02, 'POWERGRID.NS': 0.03,
                'LT.NS': 0.05,
            },
            'volatility_multiplier': 3.0
        }
    }
    
    SCENARIO_TEMPLATES = {
        'inflation_shock': {
            'name': 'High Inflation Scenario',
            'description': '70s-style stagflation: 10%+ inflation, rising rates',
            'asset_shocks': {
                'SPY': -0.20, 'QQQ': -0.30,
                'BND': -0.15, 'TLT': -0.30,
                'GLD': 0.40, 'IAU': 0.40,
                'VNQ': 0.05,
            }
        },
        'deflation_crisis': {
            'name': 'Deflationary Depression',
            'description': 'Japan-style deflation, zero rates, negative growth',
            'asset_shocks': {
                'SPY': -0.35, 'QQQ': -0.40,
                'BND': 0.20, 'TLT': 0.40,
                'GLD': -0.10,
                'VNQ': -0.40,
            }
        },
        'geopolitical_crisis': {
            'name': 'Geopolitical Shock',
            'description': 'Major geopolitical event (war, sanctions)',
            'asset_shocks': {
                'SPY': -0.15, 'QQQ': -0.20,
                'BND': 0.05, 'TLT': 0.10,
                'GLD': 0.15,
                'USO': 0.50,
                'VEA': -0.20, 'VWO': -0.30,
            }
        },
        'tech_bubble_burst': {
            'name': 'Tech Bubble Burst',
            'description': 'AI/tech bubble deflates, 60%+ tech decline',
            'asset_shocks': {
                'QQQ': -0.60, 'NVDA': -0.80, 'TSLA': -0.70,
                'AAPL': -0.45, 'MSFT': -0.50, 'GOOGL': -0.55,
                'META': -0.65, 'AMZN': -0.50,
                'SPY': -0.25,
                'BND': 0.10, 'GLD': 0.05,
            }
        },
        'dollar_crisis': {
            'name': 'US Dollar Crisis',
            'description': 'Dollar loses reserve status, massive devaluation',
            'asset_shocks': {
                'SPY': -0.30, 'BND': -0.20, 'TLT': -0.25,
                'GLD': 0.60,
                'VWO': 0.20,
                'VEA': 0.15,
            }
        },
        'mild_recession': {
            'name': 'Mild Recession',
            'description': 'Normal cyclical recession, 20% equity decline',
            'asset_shocks': {
                'SPY': -0.20, 'QQQ': -0.25,
                'BND': 0.08, 'TLT': 0.12,
                'GLD': 0.05,
                'VNQ': -0.25,
            }
        },
        'bull_market': {
            'name': 'Strong Bull Market',
            'description': 'Economic expansion, risk-on environment',
            'asset_shocks': {
                'SPY': 0.25, 'QQQ': 0.35,
                'AAPL': 0.40, 'MSFT': 0.35, 'NVDA': 0.60,
                'BND': -0.05, 'TLT': -0.10,
                'GLD': -0.10,
                'VNQ': 0.20,
            }
        },
        
        'india_rbi_rate_hike': {
            'name': 'RBI Aggressive Rate Hike',
            'description': 'RBI hikes repo rate 200bps to combat inflation',
            'asset_shocks': {
                'HDFCBANK.NS': 0.05, 'ICICIBANK.NS': 0.03, 'SBIN.NS': 0.02,
                'BAJFINANCE.NS': -0.20, 'CHOLAFIN.NS': -0.18,
                'DLF.NS': -0.15, 'GODREJPROP.NS': -0.12,
                'TATAMOTORS.NS': -0.10, 'MARUTI.NS': -0.08, 'M&M.NS': -0.08,
                'TCS.NS': 0.0, 'INFY.NS': 0.0, 'SUNPHARMA.NS': 0.02,
                'NIFTYBEES.NS': -0.08, '^NSEI': -0.08,
            }
        },
        'india_rupee_depreciation': {
            'name': 'Rupee Depreciation (20%)',
            'description': 'INR depreciates 20% against USD',
            'asset_shocks': {
                'TCS.NS': 0.18, 'INFY.NS': 0.16, 'WIPRO.NS': 0.14, 'HCLTECH.NS': 0.15,
                'SUNPHARMA.NS': 0.12, 'DRREDDY.NS': 0.14, 'CIPLA.NS': 0.10,
                'ONGC.NS': -0.15, 'BPCL.NS': -0.20, 'IOC.NS': -0.18,
                'TATAMOTORS.NS': -0.12, 'MARUTI.NS': -0.10,
                'HDFCBANK.NS': -0.08, 'ICICIBANK.NS': -0.10,
                'GOLDBEES.NS': 0.25,
            }
        },
        'india_psu_divestment': {
            'name': 'Massive PSU Divestment',
            'description': 'Government announces aggressive divestment program',
            'asset_shocks': {
                'COALINDIA.NS': 0.15, 'ONGC.NS': 0.12, 'NTPC.NS': 0.10,
                'POWERGRID.NS': 0.08, 'SBIN.NS': 0.12, 'BPCL.NS': 0.15,
                'NIFTYBEES.NS': 0.05, '^NSEI': 0.05,
                'RELIANCE.NS': 0.02, 'TCS.NS': 0.01,
            }
        },
        'india_fii_selloff': {
            'name': 'FII Mass Exodus',
            'description': 'FIIs sell $10B+ in a month (2022-style)',
            'asset_shocks': {
                'NIFTYBEES.NS': -0.12, '^NSEI': -0.12,
                'BANKBEES.NS': -0.15, 'ITBEES.NS': -0.10,
                'HDFCBANK.NS': -0.15, 'ICICIBANK.NS': -0.18, 'RELIANCE.NS': -0.12,
                'INFY.NS': -0.10, 'TCS.NS': -0.08,
                'ITC.NS': -0.03, 'COALINDIA.NS': -0.02,
                'GOLDBEES.NS': 0.08,
            }
        },
        'india_capex_boom': {
            'name': 'India Infrastructure Boom',
            'description': 'Government infrastructure push, 8%+ GDP growth',
            'asset_shocks': {
                'LT.NS': 0.30, 'ULTRACEMCO.NS': 0.25, 'SHREECEM.NS': 0.22,
                'TATASTEEL.NS': 0.28, 'JSWSTEEL.NS': 0.25,
                'ABB.NS': 0.25, 'SIEMENS.NS': 0.22,
                'HDFCBANK.NS': 0.15, 'ICICIBANK.NS': 0.18, 'SBIN.NS': 0.20,
                'NIFTYBEES.NS': 0.18, '^NSEI': 0.18,
                'TCS.NS': 0.05, 'INFY.NS': 0.05,
            }
        },
        'india_banking_crisis': {
            'name': 'India Banking/NPA Crisis',
            'description': 'Major NPA spike, NBFC contagion (IL&FS style)',
            'asset_shocks': {
                'SBIN.NS': -0.30, 'PNB.NS': -0.45, 'BANKBARODA.NS': -0.35,
                'ICICIBANK.NS': -0.25, 'AXISBANK.NS': -0.30, 'INDUSINDBK.NS': -0.35,
                'HDFCBANK.NS': -0.12, 'KOTAKBANK.NS': -0.10,
                'BAJFINANCE.NS': -0.40,
                'DLF.NS': -0.35, 'GODREJPROP.NS': -0.30,
                'HINDUNILVR.NS': 0.05, 'NESTLEIND.NS': 0.03,
                'TCS.NS': 0.02, 'INFY.NS': 0.02,
                'GOLDBEES.NS': 0.15,
            }
        },
        'india_it_boom': {
            'name': 'India IT Services Boom',
            'description': 'Digital transformation drives 25%+ IT growth',
            'asset_shocks': {
                'TCS.NS': 0.35, 'INFY.NS': 0.38, 'WIPRO.NS': 0.30,
                'HCLTECH.NS': 0.32, 'TECHM.NS': 0.28, 'LTIM.NS': 0.35,
                'COFORGE.NS': 0.40, 'PERSISTENT.NS': 0.45,
                'ITBEES.NS': 0.32,
                'NIFTYBEES.NS': 0.12, '^NSEI': 0.12,
                'HDFCBANK.NS': 0.05, 'ICICIBANK.NS': 0.05,
            }
        },
    }
    
    def __init__(self, returns: pd.DataFrame):
        self.returns = returns
        self.assets = list(returns.columns)
        self.cov_matrix = returns.cov()
        
    def run_historical_crisis(
        self,
        crisis: HistoricalCrisis,
        weights: np.ndarray
    ) -> ScenarioResult:
        crisis_data = self.HISTORICAL_CRISES[crisis]
        
        asset_returns = {}
        for i, asset in enumerate(self.assets):
            if asset in crisis_data['asset_shocks']:
                asset_returns[asset] = crisis_data['asset_shocks'][asset]
            else:
                if asset in ['BND', 'AGG', 'TLT', 'IEF', 'SHY']:
                    asset_returns[asset] = 0.05
                elif asset in ['GLD', 'IAU']:
                    asset_returns[asset] = 0.05
                else:
                    asset_returns[asset] = -0.20
        
        portfolio_return = sum(
            weights[i] * asset_returns[asset] 
            for i, asset in enumerate(self.assets)
        )
        
        max_drawdown = min(portfolio_return * 1.2, portfolio_return)
        
        base_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights))) * np.sqrt(252)
        scenario_vol = base_vol * crisis_data['volatility_multiplier']
        
        var_95 = portfolio_return * 1.65
        
        recovery_months = None
        if crisis in [HistoricalCrisis.GFC_2008]:
            recovery_months = 48
        elif crisis in [HistoricalCrisis.DOTCOM_CRASH]:
            recovery_months = 72
        elif crisis in [HistoricalCrisis.COVID_CRASH]:
            recovery_months = 5
        
        recovery_days = recovery_months * 21 if recovery_months else None
        
        return ScenarioResult(
            scenario_name=crisis_data['name'],
            portfolio_return=portfolio_return,
            portfolio_volatility=scenario_vol,
            max_drawdown=max_drawdown,
            var_95=var_95,
            recovery_days=recovery_days,
            asset_returns=asset_returns,
            description=crisis_data['description']
        )
    
    def run_custom_scenario(
        self,
        scenario_name: str,
        asset_shocks: Dict[str, float],
        weights: np.ndarray,
        description: str = "",
        volatility_multiplier: float = 2.0
    ) -> ScenarioResult:
        asset_returns = {}
        for i, asset in enumerate(self.assets):
            if asset in asset_shocks:
                asset_returns[asset] = asset_shocks[asset]
            else:
                asset_returns[asset] = -0.10
        
        portfolio_return = sum(
            weights[i] * asset_returns[asset] 
            for i, asset in enumerate(self.assets)
        )
        
        max_drawdown = min(portfolio_return * 1.2, portfolio_return)
        
        base_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights))) * np.sqrt(252)
        scenario_vol = base_vol * volatility_multiplier
        
        var_95 = portfolio_return * 1.65
        
        return ScenarioResult(
            scenario_name=scenario_name,
            portfolio_return=portfolio_return,
            portfolio_volatility=scenario_vol,
            max_drawdown=max_drawdown,
            var_95=var_95,
            recovery_days=None,
            asset_returns=asset_returns,
            description=description
        )
    
    def run_template_scenario(
        self,
        template_name: str,
        weights: np.ndarray
    ) -> ScenarioResult:
        if template_name not in self.SCENARIO_TEMPLATES:
            raise ValueError(f"Unknown template: {template_name}")
        
        template = self.SCENARIO_TEMPLATES[template_name]
        return self.run_custom_scenario(
            scenario_name=template['name'],
            asset_shocks=template['asset_shocks'],
            weights=weights,
            description=template['description']
        )
    
    def run_all_historical_crises(
        self,
        weights: np.ndarray
    ) -> StressTestResult:
        scenarios = {}
        
        for crisis in HistoricalCrisis:
            result = self.run_historical_crisis(crisis, weights)
            scenarios[crisis.value] = result
        
        returns = {k: v.portfolio_return for k, v in scenarios.items()}
        worst_case = min(returns, key=returns.get)
        best_case = max(returns, key=returns.get)
        
        avg_dd = np.mean([s.max_drawdown for s in scenarios.values()])
        
        return StressTestResult(
            portfolio_weights=weights,
            assets=self.assets,
            scenarios=scenarios,
            worst_case=worst_case,
            best_case=best_case,
            average_drawdown=avg_dd
        )
    
    def run_comprehensive_stress_test(
        self,
        weights: np.ndarray
    ) -> Dict[str, ScenarioResult]:
        results = {}
        
        for crisis in HistoricalCrisis:
            results[f"historical_{crisis.value}"] = self.run_historical_crisis(crisis, weights)
        
        for template_name in self.SCENARIO_TEMPLATES:
            results[f"scenario_{template_name}"] = self.run_template_scenario(template_name, weights)
        
        return results


if __name__ == "__main__":
    print("=" * 70)
    print("SCENARIO ENGINE v2.0 TEST")
    print("=" * 70)
    
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    
    from data_manager import DataManager
    
    dm = DataManager()
    tickers = ['SPY', 'QQQ', 'BND', 'GLD', 'AAPL', 'MSFT']
    prices, source = dm.fetch_data(tickers, period='3y')
    returns = prices.pct_change().dropna()
    
    print(f"\nAssets: {tickers}")
    
    engine = ScenarioEngine(returns)
    
    weights = np.array([0.30, 0.15, 0.25, 0.10, 0.10, 0.10])
    
    print(f"\nPortfolio: SPY 30%, QQQ 15%, BND 25%, GLD 10%, AAPL 10%, MSFT 10%")
    
    print("\n" + "=" * 70)
    print("HISTORICAL CRISIS STRESS TESTS")
    print("=" * 70)
    
    stress_test = engine.run_all_historical_crises(weights)
    
    print(f"\n{'Crisis':<35} {'Return':>10} {'Max DD':>10} {'Recovery':>12}")
    print("-" * 70)
    
    for name, result in stress_test.scenarios.items():
        recovery = f"{result.recovery_days} days" if result.recovery_days else "N/A"
        print(f"{result.scenario_name:<35} {result.portfolio_return*100:>9.1f}% {result.max_drawdown*100:>9.1f}% {recovery:>12}")
    
    print("-" * 70)
    print(f"Worst case: {stress_test.scenarios[stress_test.worst_case].scenario_name}")
    print(f"Best case:  {stress_test.scenarios[stress_test.best_case].scenario_name}")
    print(f"Average drawdown: {stress_test.average_drawdown*100:.1f}%")
    
    print("\n" + "=" * 70)
    print("SCENARIO TEMPLATES")
    print("=" * 70)
    
    print(f"\n{'Scenario':<35} {'Return':>10} {'Description':<30}")
    print("-" * 70)
    
    for template_name in engine.SCENARIO_TEMPLATES:
        result = engine.run_template_scenario(template_name, weights)
        print(f"{result.scenario_name:<35} {result.portfolio_return*100:>9.1f}% {result.description[:30]}")
    
    print("\n" + "=" * 70)
    print("✓ SCENARIO ENGINE v2.0 READY")
    print("=" * 70)
