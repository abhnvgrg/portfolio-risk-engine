from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data"


def require_data(*names: str) -> None:
    missing = [name for name in names if not (DATA / name).exists()]
    if not missing:
        return

    listed = " and ".join(f"data/{name}" for name in missing)
    if os.getenv("CI"):
        pytest.fail(f"committed test data missing from this checkout: {listed}")
    pytest.skip(f"test data not present: {listed}")


@pytest.fixture(scope="session")
def returns() -> pd.DataFrame:
    require_data("returns.csv")
    return pd.read_csv(DATA / "returns.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="session")
def optimal_portfolios() -> dict:
    require_data("optimal_portfolios.json")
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
    require_data("returns.csv", "optimal_portfolios.json")

    from fastapi.testclient import TestClient

    from api import app

    with TestClient(app) as test_client:
        yield test_client
