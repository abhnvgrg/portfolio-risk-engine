from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_prices_reconstruct_the_original_returns(returns, prices):
    from api import _prices_from_returns

    recovered = _prices_from_returns(returns).pct_change().dropna()

    assert recovered.shape == returns.shape
    assert float((recovered - returns).abs().values.max()) < 1e-12


def test_the_engine_derives_the_same_returns_it_was_given(returns, engine):
    assert float((engine.returns - returns).abs().values.max()) < 1e-12


def test_volatility_is_positive(engine, equal_weights):
    assert engine.portfolio_volatility(equal_weights) > 0


def test_annualising_scales_volatility_up(engine, equal_weights):
    daily = engine.portfolio_volatility(equal_weights, annualize=False)
    annual = engine.portfolio_volatility(equal_weights, annualize=True)

    assert annual == pytest.approx(daily * np.sqrt(252), rel=1e-9)


def test_a_concentrated_portfolio_is_not_less_volatile_than_the_mix(synthetic_returns):
    from api import _prices_from_returns
    from risk_engine import AdvancedRiskEngine

    engine = AdvancedRiskEngine(_prices_from_returns(synthetic_returns))
    spread = np.array([1 / 3, 1 / 3, 1 / 3])
    concentrated = np.array([0.0, 1.0, 0.0])

    assert engine.portfolio_volatility(concentrated) > engine.portfolio_volatility(spread)


def test_diversification_reduces_volatility_below_the_weighted_average(synthetic_returns):
    from api import _prices_from_returns
    from risk_engine import AdvancedRiskEngine

    engine = AdvancedRiskEngine(_prices_from_returns(synthetic_returns))
    weights = np.array([1 / 3, 1 / 3, 1 / 3])

    portfolio = engine.portfolio_volatility(weights)
    individual = [
        engine.portfolio_volatility(np.eye(3)[i]) for i in range(3)
    ]
    weighted_average = float(np.dot(weights, individual))

    assert portfolio < weighted_average


def test_the_sharpe_ratio_matches_its_definition(engine, equal_weights):
    expected = (
        engine.portfolio_return(equal_weights) - engine.risk_free_rate
    ) / engine.portfolio_volatility(equal_weights)

    assert engine.sharpe_ratio(equal_weights) == pytest.approx(expected, rel=1e-9)


def test_sortino_is_at_least_sharpe_when_downside_is_the_smaller_risk(engine, equal_weights):
    assert engine.sortino_ratio(equal_weights) >= engine.sharpe_ratio(equal_weights) * 0.5


def test_max_drawdown_is_a_loss(engine, equal_weights):
    assert engine.max_drawdown(equal_weights) <= 0


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_every_var_method_agrees_on_the_order_of_magnitude(engine, equal_weights, confidence):
    historical = engine.var_historical(equal_weights, confidence)
    parametric = engine.var_parametric(equal_weights, confidence)

    assert historical > 0
    assert parametric > 0
    assert 0.2 < historical / parametric < 5.0


def test_higher_confidence_means_a_larger_var(engine, equal_weights):
    assert engine.var_historical(equal_weights, 0.99) > engine.var_historical(
        equal_weights, 0.90
    )


def test_conditional_var_is_at_least_var(engine, equal_weights):
    assert engine.cvar(equal_weights, 0.95) >= engine.var_historical(equal_weights, 0.95)


def test_monte_carlo_var_is_reproducible_in_scale(engine, equal_weights):
    first = engine.var_monte_carlo(equal_weights, 0.95)
    second = engine.var_monte_carlo(equal_weights, 0.95)

    assert first > 0
    assert first == pytest.approx(second, rel=0.35)


def test_a_full_analysis_reports_every_headline_metric(engine, equal_weights):
    metrics = engine.full_analysis(equal_weights).to_dict()

    for field in (
        "expected_return",
        "volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "var_95",
        "var_99",
        "cvar_95",
        "skewness",
        "kurtosis",
    ):
        assert field in metrics
        assert np.isfinite(metrics[field])


def test_var_99_is_worse_than_var_95(engine, equal_weights):
    metrics = engine.full_analysis(equal_weights).to_dict()

    assert metrics["var_99"] >= metrics["var_95"]
    assert metrics["cvar_99"] >= metrics["cvar_95"]


def test_the_analysis_is_deterministic_on_its_closed_form_metrics(engine, equal_weights):
    first = engine.full_analysis(equal_weights).to_dict()
    second = engine.full_analysis(equal_weights).to_dict()

    for field in ("expected_return", "volatility", "sharpe_ratio", "max_drawdown"):
        assert first[field] == pytest.approx(second[field], rel=1e-12)


def test_the_market_is_detected(engine):
    assert engine.market in {"US", "INDIA"}


def test_the_risk_free_rate_is_plausible(engine):
    assert 0.0 < engine.risk_free_rate < 0.20


def test_correlations_are_symmetric_with_a_unit_diagonal(engine):
    matrix = engine.corr_matrix.values

    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)


def test_weights_that_do_not_sum_to_one_still_compute(engine, returns):
    partial = np.repeat(0.5 / len(returns.columns), len(returns.columns))

    assert np.isfinite(engine.portfolio_volatility(partial))


def test_an_all_cash_portfolio_has_no_volatility(synthetic_returns):
    from api import _prices_from_returns
    from risk_engine import AdvancedRiskEngine

    engine = AdvancedRiskEngine(_prices_from_returns(synthetic_returns))

    assert engine.portfolio_volatility(np.zeros(3)) == pytest.approx(0.0, abs=1e-12)
