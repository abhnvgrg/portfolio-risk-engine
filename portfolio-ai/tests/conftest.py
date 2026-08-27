from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data"


@pytest.fixture(scope="session")
def returns() -> pd.DataFrame:
    if not (DATA / "returns.csv").exists():
        pytest.skip("data/returns.csv is not present")
    return pd.read_csv(DATA / "returns.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="session")
def optimal_portfolios() -> dict:
    if not (DATA / "optimal_portfolios.json").exists():
        pytest.skip("data/optimal_portfolios.json is not present")
    with open(DATA / "optimal_portfolios.json", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="session")
def prices(returns) -> pd.DataFrame:
    from api import _prices_from_returns

    return _prices_from_returns(returns)


@pytest.fixture(scope="session")
def engine(prices):
    from risk_engine import AdvancedRiskEngine

    return AdvancedRiskEngine(prices)


@pytest.fixture(scope="session")
def scenarios(returns):
    from scenario_engine import ScenarioEngine

    return ScenarioEngine(returns)


@pytest.fixture(scope="session")
def equal_weights(returns) -> np.ndarray:
    count = len(returns.columns)
    return np.repeat(1.0 / count, count)


@pytest.fixture(scope="session")
def max_sharpe_weights(optimal_portfolios) -> np.ndarray:
    return np.array(optimal_portfolios["max_sharpe"]["weights"])


@pytest.fixture(scope="session")
def synthetic_returns() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    index = pd.bdate_range("2022-01-03", periods=756)
    return pd.DataFrame(
        {
            "STEADY": rng.normal(0.0006, 0.006, len(index)),
            "VOLATILE": rng.normal(0.0009, 0.022, len(index)),
            "DEFENSIVE": rng.normal(0.0002, 0.003, len(index)),
        },
        index=index,
    )


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api import app

    with TestClient(app) as test_client:
        yield test_client
