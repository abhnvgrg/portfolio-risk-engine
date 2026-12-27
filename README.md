# Portfolio Risk Engine

Give it a portfolio of US or Indian stocks and ETFs, and it answers the questions a risk desk would ask: how much could this lose on a bad day, how bad does it get after that, what would 2008 or demonetisation have done to it, and is there a better mix?

A Streamlit dashboard and a FastAPI service share the same engine, so both always report the same numbers. 117 tests run on every push.

## What it measures

- **Value at Risk** in three ways: parametric (normal returns), historical (what really happened), and Monte Carlo (10,000 simulated paths)
- **Expected shortfall (CVaR):** the average loss on the days worse than VaR
- **Drawdown, volatility, Sharpe and Sortino ratios**
- **Alpha, beta and R²** against the S&P 500 or the Nifty 50, whichever fits the portfolio

## What it does with a portfolio

- **Stress tests** it against 13 crises: seven US ones, from the dot-com crash to COVID, and six Indian ones, including demonetisation, IL&FS and the 2013 rupee crisis
- **Runs 14 what-if scenarios,** such as an RBI rate hike, a rupee fall or a tech sell-off
- **Optimises** it: maximum Sharpe, minimum volatility, risk parity, an efficient frontier, and limits per asset or sector

## Run it

```bash
git clone https://github.com/abhnvgrg/portfolio-risk-engine.git
cd portfolio-risk-engine/portfolio-ai
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dashboard, at http://localhost:8501:

```bash
streamlit run app.py
```

The API, with interactive docs at http://localhost:8000/docs:

```bash
cd src && uvicorn api:app
```

```bash
curl -X POST localhost:8000/var \
  -H "Content-Type: application/json" \
  -d '{"weights": {"SPY": 0.6, "TLT": 0.4}, "confidence": 0.95}'
```

The tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## How it is laid out

| File in `portfolio-ai/` | What it does |
| --- | --- |
| `src/risk_engine.py` | VaR, CVaR, drawdown, simulation, factor analysis |
| `src/scenario_engine.py` | The 13 crises and 14 scenarios |
| `src/optimizer.py` | The optimisers, on top of SciPy |
| `src/data_manager.py` | Prices from Yahoo Finance, with a cache; tells US and Indian tickers apart |
| `src/api.py` | The FastAPI service |
| `app.py` | The dashboard: overview, risk, optimisation, stress tests, what-if |

## What to keep in mind

- **The crises are a table of shocks, not a replay.** Each asset has an estimated move for each crisis, and assets that are not in the table get a default. Estimating those moves from past returns is the next step.
- **Monte Carlo assumes normal returns,** so it understates how often extreme days happen. Compare it with the historical figure.
- **If Yahoo Finance cannot be reached,** the data manager makes up synthetic prices so the dashboard still opens. Do not read those as results.
- It is a study project, not investment advice.
