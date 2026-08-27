from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def manager(tmp_path, monkeypatch):
    from data_manager import PortfolioManager

    monkeypatch.setattr(PortfolioManager, "PORTFOLIO_DIR", str(tmp_path / "portfolios"))
    return PortfolioManager()


@pytest.fixture
def data_manager(tmp_path, monkeypatch):
    from data_manager import DataManager, Market

    monkeypatch.setattr(DataManager, "CACHE_DIR", str(tmp_path / "cache"))
    return DataManager(market=Market.US)


def holdings(*pairs) -> list[dict]:
    return [
        {"ticker": ticker, "shares": shares, "cost_basis": cost}
        for ticker, shares, cost in pairs
    ]


def test_a_holding_values_itself_at_cost():
    from data_manager import Holding

    assert Holding("AAPL", 10, 150.0).cost_value == 1500.0


def test_a_portfolio_totals_its_holdings_and_cash():
    from data_manager import Holding, Portfolio

    portfolio = Portfolio(
        "Test", [Holding("AAPL", 10, 150.0), Holding("MSFT", 5, 200.0)], cash=500.0
    )

    assert portfolio.total_cost == 1500.0 + 1000.0 + 500.0


def test_a_portfolio_lists_its_tickers():
    from data_manager import Holding, Portfolio

    portfolio = Portfolio("Test", [Holding("AAPL", 1, 1.0), Holding("MSFT", 1, 1.0)])

    assert portfolio.tickers == ["AAPL", "MSFT"]


def test_weights_sum_to_one():
    from data_manager import Holding, Portfolio

    portfolio = Portfolio(
        "Test", [Holding("AAPL", 10, 150.0), Holding("MSFT", 5, 200.0)], cash=500.0
    )
    weights = portfolio.get_weights_by_cost()

    assert sum(weights.values()) == pytest.approx(1.0)


def test_cash_appears_as_its_own_weight():
    from data_manager import Holding, Portfolio

    portfolio = Portfolio("Test", [Holding("AAPL", 10, 100.0)], cash=1000.0)
    weights = portfolio.get_weights_by_cost()

    assert weights["CASH"] == pytest.approx(0.5)
    assert weights["AAPL"] == pytest.approx(0.5)


def test_no_cash_means_no_cash_weight():
    from data_manager import Holding, Portfolio

    weights = Portfolio("Test", [Holding("AAPL", 10, 100.0)]).get_weights_by_cost()

    assert "CASH" not in weights


def test_an_empty_portfolio_has_no_weights():
    from data_manager import Portfolio

    assert Portfolio("Empty", []).get_weights_by_cost() == {}


def test_a_portfolio_stamps_its_creation_time():
    from data_manager import Portfolio

    assert Portfolio("Test", []).created_at is not None


@pytest.mark.parametrize(
    "raw,expected",
    [("aapl", "AAPL"), ("  msft  ", "MSFT"), ("RELIANCE.NS", "RELIANCE.NS")],
)
def test_tickers_are_normalised(data_manager, raw, expected):
    assert data_manager.normalize_ticker(raw) == expected


def test_a_known_indian_stock_gains_its_suffix(data_manager):
    from data_manager import INDIAN_BLUE_CHIPS

    name = next(iter(INDIAN_BLUE_CHIPS))
    assert data_manager.normalize_ticker(name) == INDIAN_BLUE_CHIPS[name]


def test_an_existing_suffix_is_not_doubled(data_manager):
    assert data_manager.normalize_ticker("TCS.NS") == "TCS.NS"
    assert data_manager.normalize_ticker("TCS.BO") == "TCS.BO"


def test_an_all_indian_basket_is_detected(data_manager):
    from data_manager import Market

    assert data_manager.detect_market(["RELIANCE.NS", "TCS.NS"]) == Market.INDIA


def test_an_all_us_basket_is_detected(data_manager):
    from data_manager import Market

    assert data_manager.detect_market(["AAPL", "MSFT"]) == Market.US


def test_a_mixed_basket_is_detected(data_manager):
    from data_manager import Market

    assert data_manager.detect_market(["AAPL", "RELIANCE.NS"]) == Market.MIXED


def test_each_market_has_its_own_benchmark(data_manager):
    from data_manager import Market

    indian = data_manager.get_benchmark(Market.INDIA)
    american = data_manager.get_benchmark(Market.US)

    assert indian != american
    assert indian and american


def test_each_market_has_a_plausible_risk_free_rate(data_manager):
    from data_manager import Market

    for market in (Market.INDIA, Market.US):
        rate = data_manager.get_risk_free_rate(market)
        assert 0.0 < rate < 0.20


def test_indian_rates_exceed_american_ones(data_manager):
    from data_manager import Market

    assert data_manager.get_risk_free_rate(
        Market.INDIA
    ) > data_manager.get_risk_free_rate(Market.US)


def test_synthetic_data_is_produced_when_everything_else_fails(data_manager, monkeypatch):
    from data_manager import DataSource

    monkeypatch.setattr(
        data_manager, "_fetch_yfinance", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
    )
    monkeypatch.setattr(data_manager, "_load_cache", lambda tickers: None)

    data, source = data_manager.fetch_data(["AAPL", "MSFT"], period="1y")

    assert source == DataSource.SYNTHETIC
    assert list(data.columns) == ["AAPL", "MSFT"]
    assert len(data) > 100


def test_the_cache_is_used_when_the_network_fails(data_manager, monkeypatch):
    from data_manager import DataSource

    index = pd.bdate_range("2022-01-03", periods=300)
    cached = pd.DataFrame({"AAPL": range(300), "MSFT": range(300)}, index=index)
    data_manager._cache_data(cached, ["AAPL", "MSFT"])

    monkeypatch.setattr(
        data_manager, "_fetch_yfinance", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
    )

    data, source = data_manager.fetch_data(["AAPL", "MSFT"], period="1y")

    assert source == DataSource.CACHE
    assert len(data) == 300


def test_caching_writes_the_data_and_its_metadata(data_manager):
    index = pd.bdate_range("2022-01-03", periods=10)
    frame = pd.DataFrame({"AAPL": range(10)}, index=index)

    data_manager._cache_data(frame, ["AAPL"])

    cache_dir = Path(data_manager.CACHE_DIR)
    assert (cache_dir / "price_cache.csv").exists()
    meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
    assert meta["tickers"] == ["AAPL"]
    assert meta["cached_at"]


def test_an_absent_cache_returns_nothing(data_manager):
    assert data_manager._load_cache(["AAPL"]) is None


def test_a_cache_missing_most_tickers_is_refused(data_manager):
    index = pd.bdate_range("2022-01-03", periods=10)
    data_manager._cache_data(pd.DataFrame({"AAPL": range(10)}, index=index), ["AAPL"])

    assert data_manager._load_cache(["AAPL", "MSFT", "GOOG", "AMZN"]) is None


def test_synthetic_prices_are_positive(data_manager):
    data = data_manager._generate_synthetic(["AAPL", "MSFT"], "1y")

    assert (data > 0).all().all()


def test_a_portfolio_round_trips_through_disk(manager):
    manager.create_portfolio("Growth", holdings(("AAPL", 10, 150.0)), cash=250.0)

    loaded = manager.load_portfolio("Growth")

    assert loaded is not None
    assert loaded.name == "Growth"
    assert loaded.cash == 250.0
    assert loaded.holdings[0].ticker == "AAPL"
    assert loaded.holdings[0].shares == 10


def test_tickers_are_upper_cased_on_creation(manager):
    portfolio = manager.create_portfolio("Test", holdings(("aapl", 1, 1.0)))

    assert portfolio.holdings[0].ticker == "AAPL"


def test_loading_an_unknown_portfolio_returns_nothing(manager):
    assert manager.load_portfolio("never-existed") is None


def test_saved_portfolios_are_listed(manager):
    manager.create_portfolio("One", holdings(("AAPL", 1, 1.0)))
    manager.create_portfolio("Two", holdings(("MSFT", 1, 1.0)))

    assert sorted(manager.list_portfolios()) == ["One", "Two"]


def test_deleting_removes_a_portfolio(manager):
    manager.create_portfolio("Temp", holdings(("AAPL", 1, 1.0)))

    manager.delete_portfolio("Temp")

    assert manager.load_portfolio("Temp") is None
    assert "Temp" not in manager.list_portfolios()


def test_deleting_something_absent_is_not_an_error(manager):
    manager.delete_portfolio("never-existed")


@pytest.mark.parametrize(
    "name",
    [
        "../escape",
        "../../escape",
        "sub/dir",
        "sub\\dir",
        "/etc/passwd",
        "C:/Windows/win.ini",
    ],
)
def test_a_traversing_name_cannot_escape_the_directory(manager, name):
    from data_manager import InvalidPortfolioName

    with pytest.raises(InvalidPortfolioName):
        manager._portfolio_path(name)


def test_saving_under_a_traversing_name_is_refused(manager, tmp_path):
    from data_manager import InvalidPortfolioName, Portfolio

    with pytest.raises(InvalidPortfolioName):
        manager.save_portfolio(Portfolio("../../pwned", []))

    assert not (tmp_path / "pwned.json").exists()


def test_deleting_through_a_traversing_name_is_refused(manager, tmp_path):
    from data_manager import InvalidPortfolioName

    victim = tmp_path / "important.json"
    victim.write_text("{}", encoding="utf-8")

    with pytest.raises(InvalidPortfolioName):
        manager.delete_portfolio("../important")

    assert victim.exists()


def test_loading_through_a_traversing_name_is_refused(manager):
    from data_manager import InvalidPortfolioName

    with pytest.raises(InvalidPortfolioName):
        manager.load_portfolio("../../secrets")


@pytest.mark.parametrize("name", ["", "   ", "\t"])
def test_a_blank_name_is_refused(manager, name):
    from data_manager import InvalidPortfolioName

    with pytest.raises(InvalidPortfolioName):
        manager._portfolio_path(name)


def test_an_overlong_name_is_refused(manager):
    from data_manager import InvalidPortfolioName

    with pytest.raises(InvalidPortfolioName):
        manager._portfolio_path("x" * 500)


def test_an_ordinary_name_with_spaces_is_allowed(manager):
    manager.create_portfolio("India Blue Chip", holdings(("TCS.NS", 1, 100.0)))

    assert manager.load_portfolio("India Blue Chip") is not None


def test_the_resolved_path_stays_inside_the_directory(manager):
    resolved = manager._portfolio_path("Growth")

    assert os.path.dirname(resolved) == os.path.abspath(manager.PORTFOLIO_DIR)


def test_a_gain_is_reported_as_profit(manager):
    portfolio = manager.create_portfolio(
        "Test", holdings(("AAPL", 10, 100.0)), cash=500.0
    )

    value = manager.calculate_current_value(portfolio, {"AAPL": 150.0})

    assert value["total_cost"] == pytest.approx(1500.0)
    assert value["total_current"] == pytest.approx(2000.0)
    assert value["total_pnl"] == pytest.approx(500.0)
    assert value["total_pnl_pct"] == pytest.approx(500.0 / 1500.0 * 100)


def test_a_loss_is_reported_as_negative(manager):
    portfolio = manager.create_portfolio("Test", holdings(("AAPL", 10, 100.0)))

    value = manager.calculate_current_value(portfolio, {"AAPL": 60.0})

    assert value["total_pnl"] == pytest.approx(-400.0)
    assert value["total_pnl_pct"] < 0


def test_a_missing_price_falls_back_to_cost(manager):
    portfolio = manager.create_portfolio("Test", holdings(("AAPL", 10, 100.0)))

    value = manager.calculate_current_value(portfolio, {})

    assert value["total_pnl"] == pytest.approx(0.0)


def test_holding_weights_sum_to_one_minus_cash(manager):
    portfolio = manager.create_portfolio(
        "Test", holdings(("AAPL", 10, 100.0), ("MSFT", 5, 200.0)), cash=1000.0
    )

    value = manager.calculate_current_value(portfolio, {"AAPL": 100.0, "MSFT": 200.0})
    weights = sum(h["weight"] for h in value["holdings"])

    assert weights + value["cash_weight"] == pytest.approx(1.0)


def test_cash_is_counted_in_both_cost_and_current(manager):
    portfolio = manager.create_portfolio("Test", [], cash=750.0)

    value = manager.calculate_current_value(portfolio, {})

    assert value["total_cost"] == 750.0
    assert value["total_current"] == 750.0
    assert value["cash_weight"] == pytest.approx(1.0)


def test_an_empty_portfolio_does_not_divide_by_zero(manager):
    portfolio = manager.create_portfolio("Empty", [])

    value = manager.calculate_current_value(portfolio, {})

    assert value["total_pnl_pct"] == 0
    assert value["cash_weight"] == 0


def test_the_example_portfolios_are_well_formed():
    from data_manager import EXAMPLE_PORTFOLIOS

    assert EXAMPLE_PORTFOLIOS
    for name, spec in EXAMPLE_PORTFOLIOS.items():
        assert name
        assert spec
