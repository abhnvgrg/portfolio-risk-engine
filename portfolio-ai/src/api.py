from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from risk_engine import AdvancedRiskEngine, VaRMethod
from scenario_engine import HistoricalCrisis, ScenarioEngine

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RETURNS_FILE = DATA_DIR / "returns.csv"
OPTIMAL_PORTFOLIOS_FILE = DATA_DIR / "optimal_portfolios.json"

DEFAULT_ORIGINS = "http://localhost:3000,http://localhost:8501"

state: dict = {}


def _allowed_origins() -> List[str]:
    configured = os.getenv("PORTFOLIO_ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


def _prices_from_returns(returns: pd.DataFrame) -> pd.DataFrame:
    first = returns.index[0] - (returns.index[1] - returns.index[0])
    base = pd.DataFrame(
        [np.ones(len(returns.columns))], columns=returns.columns, index=[first]
    )
    return pd.concat([base, (1 + returns).cumprod()])


@asynccontextmanager
async def lifespan(_: FastAPI):
    returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)

    state["returns"] = returns
    state["assets"] = returns.columns.tolist()
    state["engine"] = AdvancedRiskEngine(_prices_from_returns(returns))
    state["scenarios"] = ScenarioEngine(returns)

    with open(OPTIMAL_PORTFOLIOS_FILE, encoding="utf-8") as handle:
        state["optimal_portfolios"] = json.load(handle)

    yield
    state.clear()


app = FastAPI(
    title="Portfolio Risk API",
    description=(
        "Risk analysis and stress testing. Serves the same AdvancedRiskEngine "
        "and ScenarioEngine the dashboard uses, so both report identical numbers."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PortfolioRequest(BaseModel):
    weights: Optional[List[float]] = None
    portfolio_type: str = "max_sharpe"
    var_method: VaRMethod = VaRMethod.HISTORICAL


class PortfolioResponse(BaseModel):
    portfolio_type: str
    weights: List[float]
    allocation: dict
    metrics: dict


class ScenarioRequest(BaseModel):
    weights: Optional[List[float]] = None
    portfolio_type: str = "max_sharpe"
    scenarios: Optional[List[str]] = None


class ScenarioResponse(BaseModel):
    portfolio_type: str
    worst_case: Optional[str] = None
    scenario_results: dict


class CrisisSummary(BaseModel):
    key: str
    name: str


class VaRRequest(BaseModel):
    weights: Optional[List[float]] = None
    portfolio_type: str = "max_sharpe"
    confidence: float = Field(0.95, gt=0.5, lt=1.0)
    method: VaRMethod = VaRMethod.HISTORICAL


def _resolve_weights(
    weights: Optional[List[float]], portfolio_type: str
) -> tuple[np.ndarray, str]:
    assets = state["assets"]
    optimal = state["optimal_portfolios"]

    if weights is not None:
        if len(weights) != len(assets):
            raise HTTPException(
                400, f"Expected {len(assets)} weights, got {len(weights)}"
            )
        if any(weight < 0 for weight in weights):
            raise HTTPException(400, "Weights must not be negative")
        if not np.isclose(sum(weights), 1.0):
            raise HTTPException(400, "Weights must sum to 1.0")
        return np.array(weights), "custom"

    if portfolio_type not in optimal:
        raise HTTPException(
            400,
            f"Unknown portfolio type: {portfolio_type}. "
            f"Available: {', '.join(sorted(optimal))}",
        )
    return np.array(optimal[portfolio_type]["weights"]), portfolio_type


@app.get("/", summary="API index")
async def root() -> dict:
    return {
        "service": "Portfolio Risk API",
        "version": "2.0.0",
        "engine": "AdvancedRiskEngine",
        "endpoints": [
            "/assets",
            "/optimal",
            "/crises",
            "/portfolio",
            "/metrics",
            "/var",
            "/simulate",
            "/health",
        ],
    }


@app.get("/assets", summary="Assets covered by the loaded dataset")
async def get_assets() -> dict:
    return {"assets": state["assets"], "count": len(state["assets"])}


@app.get("/optimal", summary="Pre-computed optimal portfolios")
async def get_optimal_portfolios() -> dict:
    return state["optimal_portfolios"]


@app.get(
    "/crises",
    response_model=List[CrisisSummary],
    summary="Historical crises available for stress testing",
)
async def list_crises() -> List[CrisisSummary]:
    engine: ScenarioEngine = state["scenarios"]
    return [
        CrisisSummary(
            key=crisis.value,
            name=engine.HISTORICAL_CRISES[crisis]["name"],
        )
        for crisis in HistoricalCrisis
    ]


@app.post(
    "/portfolio",
    response_model=PortfolioResponse,
    summary="Full risk analysis for a portfolio",
)
async def analyse_portfolio(request: PortfolioRequest) -> PortfolioResponse:
    weights, portfolio_type = _resolve_weights(request.weights, request.portfolio_type)
    engine: AdvancedRiskEngine = state["engine"]

    metrics = engine.full_analysis(weights)
    allocation = {
        asset: float(weight)
        for asset, weight in zip(state["assets"], weights, strict=True)
    }

    return PortfolioResponse(
        portfolio_type=portfolio_type,
        weights=weights.tolist(),
        allocation=allocation,
        metrics=metrics.to_dict(),
    )


@app.post("/metrics", summary="Alias of /portfolio kept for existing clients")
async def calculate_metrics(request: PortfolioRequest) -> dict:
    portfolio = await analyse_portfolio(request)
    return {
        "portfolio_type": portfolio.portfolio_type,
        "metrics": portfolio.metrics,
        "allocation": portfolio.allocation,
    }


@app.post("/var", summary="Value at Risk and Conditional VaR")
async def value_at_risk(request: VaRRequest) -> dict:
    weights, portfolio_type = _resolve_weights(request.weights, request.portfolio_type)
    engine: AdvancedRiskEngine = state["engine"]

    if request.method == VaRMethod.PARAMETRIC:
        var = engine.var_parametric(weights, request.confidence)
    elif request.method == VaRMethod.MONTE_CARLO:
        var = engine.var_monte_carlo(weights, request.confidence)
    else:
        var = engine.var_historical(weights, request.confidence)

    return {
        "portfolio_type": portfolio_type,
        "method": request.method.value,
        "confidence": request.confidence,
        "var": float(var),
        "cvar": float(engine.cvar(weights, request.confidence)),
    }


@app.post(
    "/simulate",
    response_model=ScenarioResponse,
    summary="Stress test a portfolio against historical crises",
)
async def simulate_scenarios(request: ScenarioRequest) -> ScenarioResponse:
    weights, portfolio_type = _resolve_weights(request.weights, request.portfolio_type)
    engine: ScenarioEngine = state["scenarios"]

    if request.scenarios is None:
        stress = engine.run_all_historical_crises(weights)
        results = {
            key: result.__dict__ for key, result in stress.scenarios.items()
        }
        worst_case = stress.worst_case
    else:
        known = {crisis.value: crisis for crisis in HistoricalCrisis}
        unknown = [name for name in request.scenarios if name not in known]
        if unknown:
            raise HTTPException(
                400,
                f"Unknown scenarios: {', '.join(unknown)}. See /crises for valid keys.",
            )
        results = {
            name: engine.run_historical_crisis(known[name], weights).__dict__
            for name in request.scenarios
        }
        worst_case = min(
            results, key=lambda name: results[name]["portfolio_return"]
        )

    return ScenarioResponse(
        portfolio_type=portfolio_type,
        worst_case=worst_case,
        scenario_results=json.loads(json.dumps(results, default=float)),
    )


@app.get("/health", summary="Readiness probe")
async def health_check() -> dict:
    return {
        "status": "healthy" if state.get("engine") is not None else "starting",
        "assets_loaded": len(state.get("assets", [])),
        "market": getattr(state.get("engine"), "market", None),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
