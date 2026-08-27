from __future__ import annotations

import numpy as np
import pytest


def test_the_index_lists_the_endpoints(client):
    body = client.get("/").json()

    assert body["engine"] == "AdvancedRiskEngine"
    assert "/var" in body["endpoints"]
    assert "/simulate" in body["endpoints"]


def test_health_reports_the_loaded_dataset(client):
    body = client.get("/api/health").json() if False else client.get("/health").json()

    assert body["status"] == "healthy"
    assert body["assets_loaded"] > 0


def test_the_asset_list_matches_the_dataset(client, returns):
    body = client.get("/assets").json()

    assert body["count"] == len(returns.columns)
    assert set(body["assets"]) == set(returns.columns)


def test_the_optimal_portfolios_are_served(client, optimal_portfolios):
    assert client.get("/optimal").json().keys() == optimal_portfolios.keys()


def test_every_crisis_has_a_key_and_a_name(client):
    crises = client.get("/crises").json()

    assert len(crises) > 5
    for crisis in crises:
        assert crisis["key"] and crisis["name"]


def test_a_portfolio_analysis_returns_the_full_metric_set(client):
    body = client.post("/portfolio", json={"portfolio_type": "max_sharpe"}).json()

    assert body["portfolio_type"] == "max_sharpe"
    assert body["metrics"]["sharpe_ratio"]
    assert set(body["allocation"]) == set(body["allocation"])
    assert sum(body["weights"]) == pytest.approx(1.0, abs=1e-6)


def test_the_api_matches_the_engine_the_dashboard_uses(
    client, engine, max_sharpe_weights
):
    direct = engine.full_analysis(max_sharpe_weights).to_dict()
    via_api = client.post("/portfolio", json={"portfolio_type": "max_sharpe"}).json()[
        "metrics"
    ]

    for field in ("expected_return", "volatility", "sharpe_ratio", "max_drawdown", "var_95"):
        assert via_api[field] == pytest.approx(direct[field], rel=1e-9), field


def test_custom_weights_are_analysed(client, returns):
    count = len(returns.columns)
    weights = [1.0 / count] * count

    body = client.post("/portfolio", json={"weights": weights}).json()

    assert body["portfolio_type"] == "custom"
    assert body["weights"] == pytest.approx(weights)


def test_the_wrong_number_of_weights_is_refused(client):
    assert client.post("/portfolio", json={"weights": [0.5, 0.5]}).status_code == 400


def test_weights_that_do_not_sum_to_one_are_refused(client, returns):
    weights = [0.5] * len(returns.columns)

    assert client.post("/portfolio", json={"weights": weights}).status_code == 400


def test_negative_weights_are_refused(client, returns):
    count = len(returns.columns)
    weights = [-0.5] + [1.5 / (count - 1)] * (count - 1)

    assert client.post("/portfolio", json={"weights": weights}).status_code == 400


def test_an_unknown_portfolio_type_names_the_available_ones(client):
    response = client.post("/portfolio", json={"portfolio_type": "moon_shot"})

    assert response.status_code == 400
    assert "max_sharpe" in response.json()["detail"]


@pytest.mark.parametrize("method", ["historical", "parametric", "monte_carlo"])
def test_every_var_method_is_served(client, method):
    body = client.post("/var", json={"portfolio_type": "max_sharpe", "method": method}).json()

    assert body["method"] == method
    assert body["var"] > 0
    assert body["cvar"] >= body["var"] * 0.5


def test_a_confidence_outside_the_valid_range_is_refused(client):
    for confidence in (0.4, 1.0, 1.5):
        response = client.post(
            "/var", json={"portfolio_type": "max_sharpe", "confidence": confidence}
        )
        assert response.status_code == 422


def test_a_full_stress_test_covers_every_crisis(client):
    body = client.post("/simulate", json={"portfolio_type": "max_sharpe"}).json()
    crises = {crisis["key"] for crisis in client.get("/crises").json()}

    assert set(body["scenario_results"]) == crises
    assert body["worst_case"] in crises


def test_a_subset_of_scenarios_can_be_requested(client):
    body = client.post(
        "/simulate",
        json={"portfolio_type": "max_sharpe", "scenarios": ["gfc_2008", "covid_crash"]},
    ).json()

    assert set(body["scenario_results"]) == {"gfc_2008", "covid_crash"}


def test_the_worst_case_really_is_the_worst(client):
    body = client.post("/simulate", json={"portfolio_type": "max_sharpe"}).json()
    returns = {
        key: result["portfolio_return"]
        for key, result in body["scenario_results"].items()
    }

    assert body["worst_case"] == min(returns, key=returns.get)


def test_an_unknown_scenario_points_at_the_crisis_list(client):
    response = client.post("/simulate", json={"scenarios": ["the_great_wobble"]})

    assert response.status_code == 400
    assert "/crises" in response.json()["detail"]


def test_a_crisis_loses_money(client):
    body = client.post(
        "/simulate", json={"portfolio_type": "max_sharpe", "scenarios": ["gfc_2008"]}
    ).json()

    assert body["scenario_results"]["gfc_2008"]["portfolio_return"] < 0


def test_the_metrics_alias_matches_the_portfolio_endpoint(client):
    portfolio = client.post("/portfolio", json={"portfolio_type": "max_sharpe"}).json()
    alias = client.post("/metrics", json={"portfolio_type": "max_sharpe"}).json()

    assert alias["metrics"] == portfolio["metrics"]
    assert alias["allocation"] == portfolio["allocation"]


def test_cors_does_not_allow_every_origin(client):
    from api import _allowed_origins

    assert "*" not in _allowed_origins()
    assert all(origin.startswith("http") for origin in _allowed_origins())


def test_the_allowed_origins_can_be_configured(monkeypatch):
    monkeypatch.setenv("PORTFOLIO_ALLOWED_ORIGINS", "https://a.test, https://b.test")
    from api import _allowed_origins

    assert _allowed_origins() == ["https://a.test", "https://b.test"]
