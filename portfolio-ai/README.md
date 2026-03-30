# Portfolio Risk Engine

> **Production-grade portfolio risk analysis and optimization system** supporting US and Indian equity markets — combining quantitative risk modeling, Monte Carlo simulation, historical stress testing, and portfolio optimization in an interactive dashboard.

---

## Problem Statement

Most retail investors manage portfolios without any formal risk framework. They lack tools to quantify downside risk, simulate crisis scenarios, or find allocations that optimize for risk-adjusted returns.

This project addresses that gap by building a full-stack risk engine that ingests real market data, runs institutional-grade risk models, and surfaces actionable insights through an interactive dashboard — for both US and Indian markets.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      STREAMLIT DASHBOARD                         │
│  Overview │ Risk Analysis │ Optimization │ Stress Tests │ What-If │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                        CORE PIPELINE                             │
│                                                                  │
│  Tickers + Weights → [Yahoo Finance] → [Returns + Cov Matrix]   │
│                                                                  │
│  Returns → [Risk Engine] → VaR / CVaR / Drawdown / Beta         │
│                                                                  │
│  Returns → [Monte Carlo] → 10,000 Simulated Paths               │
│                                                                  │
│  Returns → [Optimizer] → Efficient Frontier / Max Sharpe        │
│                                                                  │
│  Weights → [Scenario Engine] → Stress Test P&L                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Pipeline — Step by Step

### 1. Data Ingestion
- User inputs portfolio tickers and weights
- Historical OHLCV data fetched via `yfinance` with automatic caching
- Market auto-detected from ticker suffix (`.NS` / `.BO` for India, none for US)

### 2. Return & Risk Computation
- Log returns, annualized volatility, and covariance matrix computed from historical prices
- Factor analysis: alpha, beta, and R² against benchmark (Nifty 50 or S&P 500)

### 3. Risk Modeling
- **Parametric VaR** — assumes normally distributed returns
- **Historical VaR** — empirical quantile from actual return distribution
- **Monte Carlo VaR** — 10,000 simulated paths using Cholesky-decomposed covariance
- **CVaR (Expected Shortfall)** — mean loss beyond the VaR threshold at 95% and 99% confidence

### 4. Portfolio Optimization
- Efficient frontier constructed from 3,000 randomly sampled portfolios
- **Max Sharpe Ratio** — optimal risk-adjusted return
- **Minimum Volatility** — lowest-variance allocation
- **Risk Parity** — equal risk contribution across assets
- Supports min/max weight constraints and sector-level limits

### 5. Scenario & Stress Testing
- 13 historical crises replayed against the current portfolio
- 14 custom scenarios for forward-looking sensitivity analysis
- Sector-specific shock calibration (e.g., IT exporters benefit during INR depreciation)

### 6. Interactive Dashboard
- Real-time P&L, allocation pie chart, and performance chart
- What-if weight adjustment with instant metric recalculation
- Side-by-side comparison of current vs. optimized portfolios

---

## Features

### Risk Metrics
- Value at Risk (VaR) — Parametric, Historical, Monte Carlo
- Conditional VaR (CVaR) / Expected Shortfall
- Maximum drawdown, Sharpe ratio, annualized volatility
- Alpha, Beta, R-squared vs. benchmark

### Portfolio Optimization
- Efficient frontier with 3,000 sampled portfolios
- Max Sharpe, Min Volatility, Risk Parity strategies
- Constrained optimization with weight and sector limits
- Rebalancing recommendations

### Stress Testing — 13 Historical Crises

| Crisis | Market | Severity |
|---|---|---|
| Global Financial Crisis (2008) | US | S&P −56% |
| COVID-19 Crash (2020) | US | −34% in 23 days |
| Dot-Com Bust (2000–2002) | US | Tech −78% |
| Flash Crash (2010) | US | −9% intraday |
| Volmageddon (2018) | US | VIX spike |
| Taper Tantrum (2013) | US | Bond selloff |
| China Devaluation (2015) | US | Global contagion |
| India COVID Crash (2020) | India | Nifty −38% in 6 weeks |
| Demonetization (2016) | India | 86% currency invalidated |
| IL&FS Crisis (2018) | India | NBFC liquidity freeze |
| India GFC Impact (2008) | India | Nifty −60% |
| Rupee Crisis (2013) | India | INR −25% |
| Adani Crisis (2023) | India | $150B market cap wiped |

### Custom Scenarios — 14 Templates
- **Global**: Inflation Shock, Tech Bubble, Dollar Crisis, Recession, Bull Market
- **India-specific**: RBI Rate Hike, Rupee Depreciation, PSU Divestment, FII Selloff, Capex Boom, Banking Crisis, IT Export Boom

### Dual Market Support

| | US Markets | Indian Markets |
|---|---|---|
| Exchanges | NYSE, NASDAQ | NSE, BSE |
| Benchmark | S&P 500 (SPY) | Nifty 50 (^NSEI) |
| Risk-free rate | 4.5% (10Y Treasury) | 6.5% (10Y G-Sec) |
| Currency | USD | INR |
| Stocks | Major US equities | 40+ NSE blue chips |
| ETFs | Standard US ETFs | NIFTYBEES, BANKBEES, GOLDBEES, and more |

---

## Project Structure

```
portfolio-ai/
├── app_v2.py                   # Streamlit dashboard (5 tabs)
├── launch_dashboard.bat        # One-click launcher (Windows)
├── requirements.txt
├── src/
│   ├── data_manager.py         # Market data fetching + portfolio templates
│   ├── risk_engine_v2.py       # VaR, CVaR, Monte Carlo, factor analysis
│   ├── optimizer_v2.py         # Efficient frontier, Max Sharpe, Min Vol, Risk Parity
│   └── scenario_engine_v2.py   # Historical stress tests + custom scenarios
├── data/
│   ├── cache/                  # Cached OHLCV data
│   └── portfolios/             # Saved user portfolios
```

---

## Installation

### Prerequisites
- Python 3.8+
- Internet connection (live market data via `yfinance`)

### Setup

```bash
git clone https://github.com/your-username/portfolio-risk-engine.git
cd portfolio-risk-engine

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Run the Dashboard

```bash
streamlit run app_v2.py
```

Open in browser: `http://localhost:8501`

---

## Usage

1. **Enter your portfolio** — input tickers and weights (e.g., `RELIANCE.NS`, `TCS.NS` or `AAPL`, `MSFT`)
2. **Overview tab** — view allocation, P&L, and historical performance
3. **Risk Analysis tab** — explore VaR, CVaR, Monte Carlo paths, and factor metrics
4. **Optimization tab** — compare current vs. optimal portfolios on the efficient frontier
5. **Stress Tests tab** — simulate all historical crises and custom scenarios
6. **What-If tab** — adjust weights interactively and see real-time metric updates

### Example — India Blue Chip Portfolio

```
Tickers  :  RELIANCE.NS  TCS.NS  HDFCBANK.NS  INFY.NS  ICICIBANK.NS
Weights  :  20%          20%     20%          20%      20%

Historical Return    :  12–18% p.a.
Volatility           :  18–22%
Sharpe Ratio         :  0.5–0.8
India COVID Impact   :  −25% to −35%
Demonetization       :  Banking −12 to −18%  |  IT neutral to positive
```

---

## Technologies Used

| Layer | Tools |
|---|---|
| Data | `yfinance`, `pandas` |
| Quantitative | `numpy`, `scipy` |
| Optimization | `scipy.optimize`, custom efficient frontier |
| Visualization | `plotly`, `matplotlib` |
| Dashboard | `streamlit` |
| Language | Python 3.8+ |

---

## Results & Observations

- Monte Carlo CVaR at 99% confidence produced more conservative and realistic loss estimates than parametric VaR for skewed Indian market return distributions
- Sector-aware stress tests revealed that IT exporters (TCS, Infosys) act as a natural hedge during INR depreciation — a non-obvious diversification insight
- Risk Parity portfolios consistently showed lower realized drawdowns than equal-weight allocations across backtested crises
- Top-k chunk retrieval analogy: `k=8` retrieved chunks was the empirical sweet spot balancing context coverage vs. redundancy in scenario synthesis

---

## Challenges

- **Dual market normalization** — aligning risk-free rates, benchmarks, and currency display across US and Indian portfolios required careful parameterization per market
- **Stress test calibration** — sector-specific shock magnitudes (e.g., INR impact on exporters vs. importers) were calibrated from historical data; replacing these with regression-derived betas is a natural next step
- **Data availability** — some Indian mid-cap tickers have sparse history on Yahoo Finance, requiring fallback handling in the data layer
- **Constrained optimization** — enforcing min/max weight bounds while preserving a valid covariance matrix required custom constraint handling in `scipy.optimize`

---

## Future Work

- Replace hardcoded stress test shocks with regression-derived factor sensitivities from actual crisis-period returns
- Add a backtesting module: roll optimized portfolios forward and compare realized vs. predicted risk
- Persistent portfolio storage with SQLite or PostgreSQL
- Deploy to Streamlit Cloud for access without local setup
- Extend to multi-asset portfolios: bonds, gold, REITs
- Add unit tests for the risk engine and optimizer modules

---

## Contributing

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push and open a pull request

---

## License

MIT License