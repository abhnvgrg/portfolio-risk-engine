from __future__ import annotations

import numpy as np
import pytest


def test_every_crisis_produces_a_result(scenarios, equal_weights):
    from scenario_engine import HistoricalCrisis

    for crisis in HistoricalCrisis:
        result = scenarios.run_historical_crisis(crisis, equal_weights)
        assert result.scenario_name
        assert np.isfinite(result.portfolio_return)
        assert result.portfolio_volatility > 0


def test_a_crisis_is_a_loss(scenarios, equal_weights):
    from scenario_engine import HistoricalCrisis

    result = scenarios.run_historical_crisis(HistoricalCrisis.GFC_2008, equal_weights)

    assert result.portfolio_return < 0
    assert result.max_drawdown <= result.portfolio_return


def test_a_crisis_raises_volatility_above_the_calm_baseline(scenarios, equal_weights):
    from scenario_engine import HistoricalCrisis

    baseline = float(
        np.sqrt(
            np.dot(equal_weights.T, np.dot(scenarios.cov_matrix, equal_weights))
        )
        * np.sqrt(252)
    )
    result = scenarios.run_historical_crisis(HistoricalCrisis.GFC_2008, equal_weights)

    assert result.portfolio_volatility > baseline


def test_a_defensive_portfolio_loses_less_than_an_aggressive_one(scenarios, returns):
    from scenario_engine import HistoricalCrisis

    assets = list(returns.columns)
    if "BND" not in assets and "GLD" not in assets:
        pytest.skip("dataset has no defensive asset to test with")

    defensive_name = "BND" if "BND" in assets else "GLD"
    defensive = np.array([1.0 if a == defensive_name else 0.0 for a in assets])
    equity_name = next(a for a in assets if a != defensive_name)
    aggressive = np.array([1.0 if a == equity_name else 0.0 for a in assets])

    calm = scenarios.run_historical_crisis(HistoricalCrisis.GFC_2008, defensive)
    exposed = scenarios.run_historical_crisis(HistoricalCrisis.GFC_2008, aggressive)

    assert calm.portfolio_return > exposed.portfolio_return


def test_running_all_crises_finds_the_worst_and_best(scenarios, equal_weights):
    stress = scenarios.run_all_historical_crises(equal_weights)

    returns = {key: result.portfolio_return for key, result in stress.scenarios.items()}
    assert stress.worst_case == min(returns, key=returns.get)
    assert stress.best_case == max(returns, key=returns.get)


def test_the_average_drawdown_sits_within_the_observed_range(scenarios, equal_weights):
    stress = scenarios.run_all_historical_crises(equal_weights)
    drawdowns = [result.max_drawdown for result in stress.scenarios.values()]

    assert min(drawdowns) <= stress.average_drawdown <= max(drawdowns)


def test_a_custom_scenario_applies_the_shocks_given(scenarios, returns):
    assets = list(returns.columns)
    weights = np.repeat(1.0 / len(assets), len(assets))
    shocks = {asset: -0.5 for asset in assets}

    result = scenarios.run_custom_scenario("Everything falls", shocks, weights)

    assert result.portfolio_return == pytest.approx(-0.5, abs=1e-9)


def test_a_positive_custom_scenario_gains(scenarios, returns):
    assets = list(returns.columns)
    weights = np.repeat(1.0 / len(assets), len(assets))

    result = scenarios.run_custom_scenario(
        "Everything rises", {asset: 0.2 for asset in assets}, weights
    )

    assert result.portfolio_return == pytest.approx(0.2, abs=1e-9)


def test_scenario_results_are_deterministic(scenarios, equal_weights):
    from scenario_engine import HistoricalCrisis

    first = scenarios.run_historical_crisis(HistoricalCrisis.COVID_CRASH, equal_weights)
    second = scenarios.run_historical_crisis(HistoricalCrisis.COVID_CRASH, equal_weights)

    assert first.portfolio_return == second.portfolio_return
    assert first.max_drawdown == second.max_drawdown


def test_an_unmapped_asset_gets_a_default_shock(returns):
    import pandas as pd
    from scenario_engine import HistoricalCrisis, ScenarioEngine

    invented = returns.rename(columns={returns.columns[0]: "NOT_A_REAL_TICKER"})
    engine = ScenarioEngine(invented)
    weights = np.repeat(1.0 / len(invented.columns), len(invented.columns))

    result = engine.run_historical_crisis(HistoricalCrisis.GFC_2008, weights)

    assert "NOT_A_REAL_TICKER" in result.asset_returns
    assert np.isfinite(result.portfolio_return)


def test_the_optimizer_produces_weights_that_sum_to_one(returns):
    from optimizer import PortfolioOptimizer

    result = PortfolioOptimizer(returns).optimize_max_sharpe()

    assert sum(result.weights) == pytest.approx(1.0, abs=1e-6)
    assert all(weight >= -1e-9 for weight in result.weights)


def test_the_minimum_volatility_portfolio_really_is_less_volatile(returns):
    from optimizer import PortfolioOptimizer

    optimizer = PortfolioOptimizer(returns)
    minimum = optimizer.optimize_min_volatility()
    sharpe = optimizer.optimize_max_sharpe()

    assert minimum.volatility <= sharpe.volatility + 1e-9


def test_the_max_sharpe_portfolio_really_has_the_higher_sharpe(returns):
    from optimizer import PortfolioOptimizer

    optimizer = PortfolioOptimizer(returns)
    minimum = optimizer.optimize_min_volatility()
    sharpe = optimizer.optimize_max_sharpe()

    assert sharpe.sharpe_ratio >= minimum.sharpe_ratio - 1e-9


def test_the_max_return_portfolio_concentrates(returns):
    from optimizer import PortfolioOptimizer

    result = PortfolioOptimizer(returns).optimize_max_return()

    assert max(result.weights) > 0.9


def test_an_allocation_maps_weights_onto_asset_names(returns):
    from optimizer import PortfolioOptimizer

    result = PortfolioOptimizer(returns).optimize_max_sharpe()
    allocation = result.get_allocation()

    assert set(allocation) == set(returns.columns)
    assert sum(allocation.values()) == pytest.approx(1.0, abs=1e-6)


def test_percentage_allocations_sum_to_a_hundred(returns):
    from optimizer import PortfolioOptimizer

    result = PortfolioOptimizer(returns).optimize_max_sharpe()

    assert sum(result.get_allocation_pct().values()) == pytest.approx(100.0, abs=1e-4)


def test_optimisation_is_deterministic(returns):
    from optimizer import PortfolioOptimizer

    first = PortfolioOptimizer(returns).optimize_max_sharpe()
    second = PortfolioOptimizer(returns).optimize_max_sharpe()

    assert first.sharpe_ratio == pytest.approx(second.sharpe_ratio, rel=1e-6)
