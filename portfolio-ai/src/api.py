"""
FastAPI Backend - Day 6
REST API for portfolio analysis
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import pandas as pd
import json

from risk_engine import RiskEngine
from scenario_simulator import ScenarioSimulator

# Initialize FastAPI
app = FastAPI(
    title="Portfolio Risk API",
    description="AI-powered portfolio risk analysis and scenario simulation",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load data at startup
returns_df = None
engine = None
simulator = None
optimal_portfolios = None
assets = None

@app.on_event("startup")
async def startup_event():
    """Load data on startup"""
    global returns_df, engine, simulator, optimal_portfolios, assets
    
    # Load returns
    returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
    assets = returns_df.columns.tolist()
    
    # Initialize engine and simulator
    engine = RiskEngine(returns_df)
    simulator = ScenarioSimulator(returns_df)
    
    # Load optimal portfolios
    with open("data/optimal_portfolios.json", 'r') as f:
        optimal_portfolios = json.load(f)
    
    print("[OK] API initialized successfully")

# Request/Response models
class PortfolioRequest(BaseModel):
    weights: Optional[List[float]] = None
    portfolio_type: Optional[str] = "max_sharpe"  # or "min_volatility" or "custom"

class PortfolioResponse(BaseModel):
    portfolio_type: str
    weights: List[float]
    allocation: dict
    metrics: dict

class ScenarioRequest(BaseModel):
    weights: Optional[List[float]] = None
    portfolio_type: Optional[str] = "max_sharpe"
    scenarios: Optional[List[str]] = None

class ScenarioResponse(BaseModel):
    portfolio_type: str
    scenario_results: dict

# Endpoints
@app.get("/")
async def root():
    """API info"""
    return {
        "message": "Portfolio Risk API",
        "version": "1.0.0",
        "endpoints": [
            "/portfolio",
            "/metrics",
            "/simulate",
            "/optimal",
            "/assets"
        ]
    }

@app.get("/assets")
async def get_assets():
    """Get available assets"""
    return {
        "assets": assets,
        "count": len(assets)
    }

@app.get("/optimal")
async def get_optimal_portfolios():
    """Get pre-computed optimal portfolios"""
    return optimal_portfolios

@app.post("/portfolio", response_model=PortfolioResponse)
async def get_portfolio(request: PortfolioRequest):
    """
    Get portfolio allocation and basic metrics
    """
    # Determine weights
    if request.weights:
        if len(request.weights) != len(assets):
            raise HTTPException(400, f"Expected {len(assets)} weights, got {len(request.weights)}")
        if not np.isclose(sum(request.weights), 1.0):
            raise HTTPException(400, "Weights must sum to 1.0")
        weights = np.array(request.weights)
        portfolio_type = "custom"
    else:
        # Use optimal portfolio
        if request.portfolio_type not in optimal_portfolios:
            raise HTTPException(400, f"Unknown portfolio type: {request.portfolio_type}")
        weights = np.array(optimal_portfolios[request.portfolio_type]['weights'])
        portfolio_type = request.portfolio_type
    
    # Calculate metrics
    metrics = engine.calculate_metrics(weights)
    
    # Build allocation dict
    allocation = {asset: float(weight) for asset, weight in zip(assets, weights)}
    
    return PortfolioResponse(
        portfolio_type=portfolio_type,
        weights=weights.tolist(),
        allocation=allocation,
        metrics={
            'return': float(metrics['return']),
            'volatility': float(metrics['volatility']),
            'sharpe': float(metrics['sharpe']),
            'max_drawdown': float(metrics['max_drawdown'])
        }
    )

@app.post("/metrics")
async def calculate_metrics(request: PortfolioRequest):
    """
    Calculate detailed metrics for a portfolio
    """
    # Get portfolio
    portfolio = await get_portfolio(request)
    
    return {
        "portfolio_type": portfolio.portfolio_type,
        "metrics": portfolio.metrics,
        "allocation": portfolio.allocation
    }

@app.post("/simulate", response_model=ScenarioResponse)
async def simulate_scenarios(request: ScenarioRequest):
    """
    Run scenario analysis on a portfolio
    """
    # Determine weights
    if request.weights:
        if len(request.weights) != len(assets):
            raise HTTPException(400, f"Expected {len(assets)} weights, got {len(request.weights)}")
        weights = np.array(request.weights)
        portfolio_type = "custom"
    else:
        if request.portfolio_type not in optimal_portfolios:
            raise HTTPException(400, f"Unknown portfolio type: {request.portfolio_type}")
        weights = np.array(optimal_portfolios[request.portfolio_type]['weights'])
        portfolio_type = request.portfolio_type
    
    # Determine scenarios to run
    if request.scenarios:
        scenario_names = request.scenarios
    else:
        scenario_names = list(simulator.scenarios.keys())
    
    # Run scenarios
    results = {}
    for scenario_name in scenario_names:
        if scenario_name not in simulator.scenarios:
            continue
        metrics = simulator.simulate_scenario(scenario_name, weights)
        results[scenario_name] = {
            'return': float(metrics['return']),
            'volatility': float(metrics['volatility']),
            'sharpe': float(metrics['sharpe']),
            'max_drawdown': float(metrics['max_drawdown'])
        }
    
    return ScenarioResponse(
        portfolio_type=portfolio_type,
        scenario_results=results
    )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "data_loaded": returns_df is not None,
        "engine_ready": engine is not None,
        "simulator_ready": simulator is not None
    }

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("DAY 6: FASTAPI BACKEND")
    print("=" * 50)
    print("\nStarting API server...")
    print("API will be available at: http://localhost:8000")
    print("Docs available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
