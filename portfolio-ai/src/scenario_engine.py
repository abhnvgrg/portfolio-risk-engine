"""
Scenario Engine v2.0
Historical Stress Tests + Custom Scenario Builder
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta


class HistoricalCrisis(Enum):
    """Major market crises for stress testing"""
    # Global/US Crises
    DOTCOM_CRASH = "dotcom_crash"           # 2000-2002
    GFC_2008 = "gfc_2008"                   # 2008 Financial Crisis
    FLASH_CRASH_2010 = "flash_crash_2010"   # May 6, 2010
    CHINA_DEVALUE_2015 = "china_2015"       # Aug 2015
    COVID_CRASH = "covid_crash"             # Feb-Mar 2020
    VOLMAGEDDON = "volmageddon"             # Feb 2018
    TAPER_TANTRUM = "taper_tantrum"         # 2013
    
    # India-Specific Crises
    INDIA_DEMONETIZATION = "india_demonetization"  # Nov 2016
    INDIA_COVID = "india_covid"                    # Mar 2020
    INDIA_IL_FS_CRISIS = "india_ilfs"              # Sep 2018
    INDIA_NIFTY_2008 = "india_2008"                # 2008 GFC India impact
    INDIA_RUPEE_CRISIS_2013 = "india_rupee_2013"   # Aug 2013
    INDIA_ADANI_CRISIS = "india_adani_2023"        # Jan 2023


@dataclass
class ScenarioResult:
    """Result of scenario analysis"""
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
    """Complete stress test results"""
    portfolio_weights: np.ndarray
    assets: List[str]
    scenarios: Dict[str, ScenarioResult]
    worst_case: str
    best_case: str
    average_drawdown: float


class ScenarioEngine:
    """
    Professional scenario analysis engine with:
    - Historical crisis replay
    - Custom scenario builder
    - Multi-factor stress tests
    """
    
    # Historical crisis parameters (empirically calibrated)
    HISTORICAL_CRISES = {
        HistoricalCrisis.DOTCOM_CRASH: {
            'name': 'Dot-Com Crash (2000-2002)',
            'description': '78% tech decline, 49% S&P decline over 2.5 years',
            'duration_months': 30,
            'asset_shocks': {
                # Equities hammered, especially tech
                'SPY': -0.49, 'VOO': -0.49, 'IVV': -0.49,
                'QQQ': -0.78, 'AAPL': -0.80, 'MSFT': -0.65,
                'GOOGL': -0.30, 'AMZN': -0.94, 'META': -0.50,
                'NVDA': -0.90, 'TSLA': -0.80,
                # Bonds rally
                'BND': 0.25, 'AGG': 0.25, 'TLT': 0.35, 'IEF': 0.20,
                # Gold up moderately
                'GLD': 0.15, 'IAU': 0.15,
                # International also down
                'VEA': -0.40, 'EFA': -0.40, 'VWO': -0.35, 'EEM': -0.35,
                # REITs mixed
                'VNQ': 0.05, 'IYR': 0.05,
            },
            'volatility_multiplier': 1.5
        },
        HistoricalCrisis.GFC_2008: {
            'name': 'Global Financial Crisis (2008)',
            'description': '56% S&P decline, Lehman collapse, credit freeze',
            'duration_months': 17,
            'asset_shocks': {
                # Massive equity decline
                'SPY': -0.56, 'VOO': -0.56, 'IVV': -0.56,
                'QQQ': -0.50, 'AAPL': -0.57, 'MSFT': -0.45,
                'GOOGL': -0.56, 'AMZN': -0.45, 'META': -0.50,
                'NVDA': -0.75, 'TSLA': -0.80,
                # Treasuries rally (flight to safety)
                'BND': 0.05, 'AGG': 0.05, 'TLT': 0.33, 'IEF': 0.15,
                # Gold initially down then up
                'GLD': 0.05, 'IAU': 0.05,
                # International crushed
                'VEA': -0.58, 'EFA': -0.58, 'VWO': -0.60, 'EEM': -0.60,
                # REITs destroyed
                'VNQ': -0.68, 'IYR': -0.68,
                # Financials destroyed
                'XLF': -0.80,
            },
            'volatility_multiplier': 3.0
        },
        HistoricalCrisis.FLASH_CRASH_2010: {
            'name': 'Flash Crash (May 6, 2010)',
            'description': '9% intraday drop, recovered same day',
            'duration_months': 0.03,  # Single day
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
                # Rapid decline
                'SPY': -0.34, 'VOO': -0.34, 'IVV': -0.34,
                'QQQ': -0.28, 'AAPL': -0.30, 'MSFT': -0.25,
                'GOOGL': -0.30, 'AMZN': -0.15, 'META': -0.35,
                'NVDA': -0.30, 'TSLA': -0.60,
                # Bonds initially rally then sell off
                'BND': -0.02, 'AGG': -0.02, 'TLT': 0.15, 'IEF': 0.08,
                # Gold up
                'GLD': 0.03, 'IAU': 0.03,
                # International crushed
                'VEA': -0.35, 'EFA': -0.35, 'VWO': -0.32, 'EEM': -0.32,
                # Oil crashed
                'USO': -0.70,
                # REITs down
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
                # Bonds crushed
                'BND': -0.05, 'AGG': -0.05, 'TLT': -0.15, 'IEF': -0.08,
                # Gold down
                'GLD': -0.25, 'IAU': -0.25,
                # EM hit hard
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
        
        # ========== INDIA-SPECIFIC CRISES ==========
        HistoricalCrisis.INDIA_DEMONETIZATION: {
            'name': 'India Demonetization (Nov 2016)',
            'description': 'PM Modi announced ban on Rs 500/1000 notes, 86% currency invalidated',
            'duration_months': 3,
            'asset_shocks': {
                # Indian indices
                'NIFTYBEES.NS': -0.08, '^NSEI': -0.08, '^BSESN': -0.08,
                # Banking hit hard initially
                'HDFCBANK.NS': -0.12, 'ICICIBANK.NS': -0.15, 'AXISBANK.NS': -0.18,
                'SBIN.NS': -0.10, 'KOTAKBANK.NS': -0.08, 'INDUSINDBK.NS': -0.16,
                # Real estate crushed
                'DLF.NS': -0.25, 'GODREJPROP.NS': -0.20, 'OBEROIRLTY.NS': -0.22,
                # Consumer hit
                'TITAN.NS': -0.12, 'ITC.NS': -0.08,
                # IT and export neutral (dollar earnings)
                'TCS.NS': 0.02, 'INFY.NS': 0.01, 'WIPRO.NS': 0.0,
                # FMCG resilient
                'HINDUNILVR.NS': -0.03, 'NESTLEIND.NS': -0.02,
                # Gold ETF up (safe haven)
                'GOLDBEES.NS': 0.08,
            },
            'volatility_multiplier': 2.5
        },
        HistoricalCrisis.INDIA_COVID: {
            'name': 'India COVID Crash (Mar 2020)',
            'description': 'Nifty crashed 38% in 6 weeks, nationwide lockdown announced',
            'duration_months': 1.5,
            'asset_shocks': {
                # Indices crashed
                'NIFTYBEES.NS': -0.38, '^NSEI': -0.38, '^BSESN': -0.38,
                'BANKBEES.NS': -0.45, 'ITBEES.NS': -0.30,
                # Large caps
                'RELIANCE.NS': -0.35, 'TCS.NS': -0.28, 'HDFCBANK.NS': -0.40,
                'INFY.NS': -0.25, 'ICICIBANK.NS': -0.45, 'SBIN.NS': -0.48,
                # Banking sector crushed (NPA fears)
                'AXISBANK.NS': -0.50, 'INDUSINDBK.NS': -0.55, 'KOTAKBANK.NS': -0.35,
                # Auto hit hard
                'TATAMOTORS.NS': -0.55, 'MARUTI.NS': -0.35, 'M&M.NS': -0.40,
                # Aviation/travel crushed
                'INDIGO.NS': -0.50, 'IRCTC.NS': -0.40,
                # Pharma benefited
                'SUNPHARMA.NS': -0.10, 'DRREDDY.NS': -0.08, 'CIPLA.NS': -0.05,
                # IT (WFH beneficiaries)
                'WIPRO.NS': -0.20, 'HCLTECH.NS': -0.22,
                # Gold rallied
                'GOLDBEES.NS': 0.15,
            },
            'volatility_multiplier': 5.0
        },
        HistoricalCrisis.INDIA_IL_FS_CRISIS: {
            'name': 'IL&FS Crisis (Sep 2018)',
            'description': 'IL&FS default triggered NBFC liquidity crisis',
            'duration_months': 6,
            'asset_shocks': {
                # Indices moderate decline
                'NIFTYBEES.NS': -0.12, '^NSEI': -0.12,
                # NBFCs crushed
                'BAJFINANCE.NS': -0.35, 'CHOLAFIN.NS': -0.40,
                'PNBHOUSING.NS': -0.55, 'DHFL.NS': -0.90,  # DHFL essentially went bust
                'IBULHSGFIN.NS': -0.60,
                # Banking affected
                'HDFCBANK.NS': -0.08, 'ICICIBANK.NS': -0.18, 'AXISBANK.NS': -0.20,
                'YESBANK.NS': -0.45,  # Yes Bank had major exposure
                # Real estate hit
                'DLF.NS': -0.25, 'GODREJPROP.NS': -0.18,
                # IT neutral
                'TCS.NS': 0.0, 'INFY.NS': 0.02,
                # Large caps resilient
                'RELIANCE.NS': 0.05, 'HINDUNILVR.NS': 0.03,
            },
            'volatility_multiplier': 2.5
        },
        HistoricalCrisis.INDIA_NIFTY_2008: {
            'name': 'India GFC Impact (2008)',
            'description': 'Nifty crashed 60% from Jan 2008 peak to Oct 2008 bottom',
            'duration_months': 12,
            'asset_shocks': {
                # Massive decline
                'NIFTYBEES.NS': -0.60, '^NSEI': -0.60, '^BSESN': -0.60,
                # Large caps crushed
                'RELIANCE.NS': -0.65, 'TCS.NS': -0.45, 'INFY.NS': -0.48,
                'HDFCBANK.NS': -0.55, 'ICICIBANK.NS': -0.75,
                # Metals/infra worst hit
                'TATASTEEL.NS': -0.80, 'JSWSTEEL.NS': -0.78, 'HINDALCO.NS': -0.75,
                'LT.NS': -0.70, 'DLF.NS': -0.85,
                # Banking
                'SBIN.NS': -0.65, 'AXISBANK.NS': -0.70,
                # Auto
                'TATAMOTORS.NS': -0.75, 'MARUTI.NS': -0.55,
                # IT (rupee depreciation helped)
                'WIPRO.NS': -0.40, 'HCLTECH.NS': -0.45,
                # FMCG defensive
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
                # Indices down
                'NIFTYBEES.NS': -0.15, '^NSEI': -0.15,
                # IT benefited (dollar earnings)
                'TCS.NS': 0.10, 'INFY.NS': 0.08, 'WIPRO.NS': 0.06, 'HCLTECH.NS': 0.07,
                # Oil & importers crushed
                'ONGC.NS': -0.20, 'BPCL.NS': -0.25, 'IOC.NS': -0.22,
                # Banks hit (rate hikes)
                'HDFCBANK.NS': -0.12, 'ICICIBANK.NS': -0.18, 'SBIN.NS': -0.20,
                # Auto (import content)
                'TATAMOTORS.NS': -0.18, 'MARUTI.NS': -0.15,
                # Pharma export beneficiary
                'SUNPHARMA.NS': 0.05, 'DRREDDY.NS': 0.08,
                # Gold in INR soared
                'GOLDBEES.NS': 0.25,
            },
            'volatility_multiplier': 2.5
        },
        HistoricalCrisis.INDIA_ADANI_CRISIS: {
            'name': 'Adani Crisis (Jan 2023)',
            'description': 'Hindenburg report wiped $150B from Adani group',
            'duration_months': 2,
            'asset_shocks': {
                # Adani stocks crashed
                'ADANIENT.NS': -0.60, 'ADANIPORTS.NS': -0.35,
                'ADANIPOWER.NS': -0.45, 'ADANIGREEN.NS': -0.55,
                # Banking exposure (PSU banks)
                'SBIN.NS': -0.08, 'PNB.NS': -0.10, 'BANKBARODA.NS': -0.08,
                # Broader market minor impact
                'NIFTYBEES.NS': -0.03, '^NSEI': -0.03,
                # Large caps unaffected/benefited
                'RELIANCE.NS': 0.02, 'TCS.NS': 0.01, 'HDFCBANK.NS': 0.02,
                # Infrastructure/power peers
                'NTPC.NS': 0.02, 'POWERGRID.NS': 0.03,  # Benefited as alternatives
                'LT.NS': 0.05,  # Benefited
            },
            'volatility_multiplier': 3.0
        }
    }
    
    # Custom scenario templates
    SCENARIO_TEMPLATES = {
        'inflation_shock': {
            'name': 'High Inflation Scenario',
            'description': '70s-style stagflation: 10%+ inflation, rising rates',
            'asset_shocks': {
                'SPY': -0.20, 'QQQ': -0.30,
                'BND': -0.15, 'TLT': -0.30,
                'GLD': 0.40, 'IAU': 0.40,
                'VNQ': 0.05,  # Real assets hold
            }
        },
        'deflation_crisis': {
            'name': 'Deflationary Depression',
            'description': 'Japan-style deflation, zero rates, negative growth',
            'asset_shocks': {
                'SPY': -0.35, 'QQQ': -0.40,
                'BND': 0.20, 'TLT': 0.40,  # Bonds rally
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
                'GLD': 0.15,  # Flight to safety
                'USO': 0.50,  # Oil spikes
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
                'SPY': -0.25,  # Less affected
                'BND': 0.10, 'GLD': 0.05,
            }
        },
        'dollar_crisis': {
            'name': 'US Dollar Crisis',
            'description': 'Dollar loses reserve status, massive devaluation',
            'asset_shocks': {
                'SPY': -0.30, 'BND': -0.20, 'TLT': -0.25,
                'GLD': 0.60,  # Gold soars
                'VWO': 0.20,  # International benefits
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
        
        # ========== INDIA-SPECIFIC SCENARIO TEMPLATES ==========
        'india_rbi_rate_hike': {
            'name': 'RBI Aggressive Rate Hike',
            'description': 'RBI hikes repo rate 200bps to combat inflation',
            'asset_shocks': {
                # Banks benefit from NIMs but suffer from bond losses
                'HDFCBANK.NS': 0.05, 'ICICIBANK.NS': 0.03, 'SBIN.NS': 0.02,
                # NBFCs crushed
                'BAJFINANCE.NS': -0.20, 'CHOLAFIN.NS': -0.18,
                # Real estate hit
                'DLF.NS': -0.15, 'GODREJPROP.NS': -0.12,
                # Auto (loan dependent)
                'TATAMOTORS.NS': -0.10, 'MARUTI.NS': -0.08, 'M&M.NS': -0.08,
                # IT and pharma neutral (export)
                'TCS.NS': 0.0, 'INFY.NS': 0.0, 'SUNPHARMA.NS': 0.02,
                # Index moderate decline
                'NIFTYBEES.NS': -0.08, '^NSEI': -0.08,
            }
        },
        'india_rupee_depreciation': {
            'name': 'Rupee Depreciation (20%)',
            'description': 'INR depreciates 20% against USD',
            'asset_shocks': {
                # IT massive beneficiary
                'TCS.NS': 0.18, 'INFY.NS': 0.16, 'WIPRO.NS': 0.14, 'HCLTECH.NS': 0.15,
                # Pharma export beneficiary
                'SUNPHARMA.NS': 0.12, 'DRREDDY.NS': 0.14, 'CIPLA.NS': 0.10,
                # Oil importers crushed
                'ONGC.NS': -0.15, 'BPCL.NS': -0.20, 'IOC.NS': -0.18,
                # Auto (import content)
                'TATAMOTORS.NS': -0.12, 'MARUTI.NS': -0.10,
                # Banks (FII outflows)
                'HDFCBANK.NS': -0.08, 'ICICIBANK.NS': -0.10,
                # Gold in INR soars
                'GOLDBEES.NS': 0.25,
            }
        },
        'india_psu_divestment': {
            'name': 'Massive PSU Divestment',
            'description': 'Government announces aggressive divestment program',
            'asset_shocks': {
                # PSU stocks rally on efficiency expectations
                'COALINDIA.NS': 0.15, 'ONGC.NS': 0.12, 'NTPC.NS': 0.10,
                'POWERGRID.NS': 0.08, 'SBIN.NS': 0.12, 'BPCL.NS': 0.15,
                # Broader market positive
                'NIFTYBEES.NS': 0.05, '^NSEI': 0.05,
                # Private sector neutral
                'RELIANCE.NS': 0.02, 'TCS.NS': 0.01,
            }
        },
        'india_fii_selloff': {
            'name': 'FII Mass Exodus',
            'description': 'FIIs sell $10B+ in a month (2022-style)',
            'asset_shocks': {
                # Indices down
                'NIFTYBEES.NS': -0.12, '^NSEI': -0.12,
                'BANKBEES.NS': -0.15, 'ITBEES.NS': -0.10,
                # FII heavy weights crushed
                'HDFCBANK.NS': -0.15, 'ICICIBANK.NS': -0.18, 'RELIANCE.NS': -0.12,
                'INFY.NS': -0.10, 'TCS.NS': -0.08,
                # Retail favorites resilient
                'ITC.NS': -0.03, 'COALINDIA.NS': -0.02,
                # Gold beneficiary
                'GOLDBEES.NS': 0.08,
            }
        },
        'india_capex_boom': {
            'name': 'India Infrastructure Boom',
            'description': 'Government infrastructure push, 8%+ GDP growth',
            'asset_shocks': {
                # Infra/capex stocks soar
                'LT.NS': 0.30, 'ULTRACEMCO.NS': 0.25, 'SHREECEM.NS': 0.22,
                'TATASTEEL.NS': 0.28, 'JSWSTEEL.NS': 0.25,
                # Capital goods
                'ABB.NS': 0.25, 'SIEMENS.NS': 0.22,
                # Banks benefit
                'HDFCBANK.NS': 0.15, 'ICICIBANK.NS': 0.18, 'SBIN.NS': 0.20,
                # Indices rally
                'NIFTYBEES.NS': 0.18, '^NSEI': 0.18,
                # IT neutral (not infra play)
                'TCS.NS': 0.05, 'INFY.NS': 0.05,
            }
        },
        'india_banking_crisis': {
            'name': 'India Banking/NPA Crisis',
            'description': 'Major NPA spike, NBFC contagion (IL&FS style)',
            'asset_shocks': {
                # PSU banks crushed
                'SBIN.NS': -0.30, 'PNB.NS': -0.45, 'BANKBARODA.NS': -0.35,
                # Private banks hit
                'ICICIBANK.NS': -0.25, 'AXISBANK.NS': -0.30, 'INDUSINDBK.NS': -0.35,
                # HDFC relatively safe
                'HDFCBANK.NS': -0.12, 'KOTAKBANK.NS': -0.10,
                # NBFCs destroyed
                'BAJFINANCE.NS': -0.40,
                # Real estate crushed
                'DLF.NS': -0.35, 'GODREJPROP.NS': -0.30,
                # Safe havens
                'HINDUNILVR.NS': 0.05, 'NESTLEIND.NS': 0.03,
                'TCS.NS': 0.02, 'INFY.NS': 0.02,
                'GOLDBEES.NS': 0.15,
            }
        },
        'india_it_boom': {
            'name': 'India IT Services Boom',
            'description': 'Digital transformation drives 25%+ IT growth',
            'asset_shocks': {
                # IT sector soars
                'TCS.NS': 0.35, 'INFY.NS': 0.38, 'WIPRO.NS': 0.30,
                'HCLTECH.NS': 0.32, 'TECHM.NS': 0.28, 'LTIM.NS': 0.35,
                'COFORGE.NS': 0.40, 'PERSISTENT.NS': 0.45,
                # IT ETF
                'ITBEES.NS': 0.32,
                # Index benefits
                'NIFTYBEES.NS': 0.12, '^NSEI': 0.12,
                # Banks neutral
                'HDFCBANK.NS': 0.05, 'ICICIBANK.NS': 0.05,
            }
        },
    }
    
    def __init__(self, returns: pd.DataFrame):
        """
        Initialize scenario engine
        
        Args:
            returns: DataFrame of historical returns
        """
        self.returns = returns
        self.assets = list(returns.columns)
        self.cov_matrix = returns.cov()
        
    def run_historical_crisis(
        self,
        crisis: HistoricalCrisis,
        weights: np.ndarray
    ) -> ScenarioResult:
        """
        Simulate portfolio through historical crisis
        """
        crisis_data = self.HISTORICAL_CRISES[crisis]
        
        # Get asset shocks, default to -15% for unmapped assets
        asset_returns = {}
        for i, asset in enumerate(self.assets):
            if asset in crisis_data['asset_shocks']:
                asset_returns[asset] = crisis_data['asset_shocks'][asset]
            else:
                # Default based on asset class guess
                if asset in ['BND', 'AGG', 'TLT', 'IEF', 'SHY']:
                    asset_returns[asset] = 0.05  # Bonds usually safe
                elif asset in ['GLD', 'IAU']:
                    asset_returns[asset] = 0.05  # Gold usually safe
                else:
                    asset_returns[asset] = -0.20  # Default equity-like
        
        # Calculate portfolio return
        portfolio_return = sum(
            weights[i] * asset_returns[asset] 
            for i, asset in enumerate(self.assets)
        )
        
        # Estimate max drawdown (usually worse than total return)
        max_drawdown = min(portfolio_return * 1.2, portfolio_return)
        
        # Estimate volatility
        base_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights))) * np.sqrt(252)
        scenario_vol = base_vol * crisis_data['volatility_multiplier']
        
        # Estimate VaR (simplified)
        var_95 = portfolio_return * 1.65  # Approximate
        
        # Recovery time estimate
        recovery_months = None
        if crisis in [HistoricalCrisis.GFC_2008]:
            recovery_months = 48  # 4 years to recover
        elif crisis in [HistoricalCrisis.DOTCOM_CRASH]:
            recovery_months = 72  # 6 years
        elif crisis in [HistoricalCrisis.COVID_CRASH]:
            recovery_months = 5  # Very fast V-shaped
        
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
        """
        Run custom user-defined scenario
        """
        # Get asset shocks
        asset_returns = {}
        for i, asset in enumerate(self.assets):
            if asset in asset_shocks:
                asset_returns[asset] = asset_shocks[asset]
            else:
                asset_returns[asset] = -0.10  # Default assumption
        
        # Calculate portfolio return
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
        """
        Run a pre-built scenario template
        """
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
        """
        Run portfolio through all historical crises
        """
        scenarios = {}
        
        for crisis in HistoricalCrisis:
            result = self.run_historical_crisis(crisis, weights)
            scenarios[crisis.value] = result
        
        # Find worst and best case
        returns = {k: v.portfolio_return for k, v in scenarios.items()}
        worst_case = min(returns, key=returns.get)
        best_case = max(returns, key=returns.get)
        
        # Average drawdown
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
        """
        Run all scenarios (historical + templates)
        """
        results = {}
        
        # Historical crises
        for crisis in HistoricalCrisis:
            results[f"historical_{crisis.value}"] = self.run_historical_crisis(crisis, weights)
        
        # Template scenarios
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
    
    # Initialize engine
    engine = ScenarioEngine(returns)
    
    # Test portfolio (60/40 with some tech)
    weights = np.array([0.30, 0.15, 0.25, 0.10, 0.10, 0.10])  # SPY, QQQ, BND, GLD, AAPL, MSFT
    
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
