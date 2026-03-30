"""
Professional Dashboard v2.0
Multi-page Streamlit app with comprehensive portfolio analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_manager import DataManager, PortfolioManager, Portfolio, Holding, EXAMPLE_PORTFOLIOS, Market, INDIAN_BLUE_CHIPS, INDIAN_ETFS
from risk_engine_v2 import AdvancedRiskEngine, VaRMethod
from optimizer_v2 import PortfolioOptimizer
from scenario_engine_v2 import ScenarioEngine, HistoricalCrisis

# Page config
st.set_page_config(
    page_title="AI Portfolio Risk Analyzer Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1e3a8a, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #475569;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 24px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = None
if 'prices' not in st.session_state:
    st.session_state.prices = None
if 'data_source' not in st.session_state:
    st.session_state.data_source = None

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/combo-chart.png", width=80)
    st.markdown("## 📊 Portfolio Analyzer Pro")
    st.markdown("---")
    
    # Portfolio Input Mode
    st.markdown("### 📁 Portfolio Setup")
    input_mode = st.radio(
        "Choose input method:",
        ["📋 Example Portfolio", "✏️ Custom Portfolio", "📤 Load Saved"],
        label_visibility="collapsed"
    )
    
    if input_mode == "📋 Example Portfolio":
        # Market selector
        market_filter = st.radio(
            "Market:",
            ["All", "US 🇺🇸", "India 🇮🇳"],
            horizontal=True
        )
        
        # Filter portfolios by market
        if market_filter == "US 🇺🇸":
            filtered_portfolios = {k: v for k, v in EXAMPLE_PORTFOLIOS.items() 
                                   if v.get('market', 'US') == 'US'}
        elif market_filter == "India 🇮🇳":
            filtered_portfolios = {k: v for k, v in EXAMPLE_PORTFOLIOS.items() 
                                   if v.get('market', 'US') == 'INDIA'}
        else:
            filtered_portfolios = EXAMPLE_PORTFOLIOS
        
        example = st.selectbox(
            "Select example portfolio:",
            list(filtered_portfolios.keys()),
            format_func=lambda x: f"{filtered_portfolios[x]['name']} ({'INR' if filtered_portfolios[x].get('market') == 'INDIA' else 'USD'})"
        )
        
        if st.button("Load Example", type="primary", use_container_width=True):
            pm = PortfolioManager()
            ex_data = EXAMPLE_PORTFOLIOS[example]
            portfolio = pm.create_portfolio(
                name=ex_data['name'],
                holdings=ex_data['holdings'],
                cash=ex_data['cash']
            )
            st.session_state.portfolio = portfolio
            st.session_state.prices = None  # Reset prices
            st.session_state.market = ex_data.get('market', 'US')
            st.success(f"Loaded: {portfolio.name}")
    
    elif input_mode == "✏️ Custom Portfolio":
        st.markdown("**Enter your holdings:**")
        
        # Market selector for custom portfolios
        custom_market = st.radio(
            "Select market:",
            ["US 🇺🇸", "India 🇮🇳 (NSE)"],
            horizontal=True
        )
        
        is_indian = "India" in custom_market
        
        # Show ticker hints
        if is_indian:
            st.caption("💡 Indian tickers: RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, NIFTYBEES.NS")
        else:
            st.caption("💡 US tickers: AAPL, MSFT, SPY, QQQ, GLD")
        
        # Dynamic ticker input
        n_holdings = st.number_input("Number of holdings:", 1, 20, 5)
        
        holdings = []
        currency_symbol = "₹" if is_indian else "$"
        
        for i in range(n_holdings):
            col1, col2, col3 = st.columns([2, 1.5, 1.5])
            with col1:
                placeholder = "RELIANCE.NS" if is_indian else "AAPL"
                ticker = st.text_input(f"Ticker {i+1}", key=f"ticker_{i}", placeholder=placeholder)
            with col2:
                shares = st.number_input(f"Shares", key=f"shares_{i}", min_value=0.0, value=10.0)
            with col3:
                default_cost = 1500.0 if is_indian else 100.0
                cost = st.number_input(f"Cost {currency_symbol}", key=f"cost_{i}", min_value=0.01, value=default_cost)
            
            if ticker:
                # Auto-add .NS suffix for Indian stocks if missing
                ticker_upper = ticker.upper().strip()
                if is_indian and not ticker_upper.endswith('.NS') and not ticker_upper.endswith('.BO'):
                    # Check if it's a known Indian ticker
                    if ticker_upper in INDIAN_BLUE_CHIPS:
                        ticker_upper = INDIAN_BLUE_CHIPS[ticker_upper]
                    elif ticker_upper in INDIAN_ETFS:
                        ticker_upper = INDIAN_ETFS[ticker_upper]
                    else:
                        ticker_upper = f"{ticker_upper}.NS"
                holdings.append({'ticker': ticker_upper, 'shares': shares, 'cost_basis': cost})
        
        cash_default = 100000.0 if is_indian else 5000.0
        cash = st.number_input(f"Cash balance ({currency_symbol}):", 0.0, 100000000.0, cash_default)
        portfolio_name = st.text_input("Portfolio name:", "My Portfolio")
        
        if st.button("Create Portfolio", type="primary", use_container_width=True):
            if holdings:
                pm = PortfolioManager()
                portfolio = pm.create_portfolio(
                    name=portfolio_name,
                    holdings=holdings,
                    cash=cash
                )
                st.session_state.portfolio = portfolio
                st.session_state.prices = None
                st.session_state.market = 'INDIA' if is_indian else 'US'
                st.success(f"Created: {portfolio.name}")
            else:
                st.error("Add at least one holding!")
    
    else:  # Load Saved
        pm = PortfolioManager()
        saved = pm.list_portfolios()
        if saved:
            selected = st.selectbox("Select portfolio:", saved)
            if st.button("Load", type="primary", use_container_width=True):
                portfolio = pm.load_portfolio(selected)
                st.session_state.portfolio = portfolio
                st.session_state.prices = None
                st.success(f"Loaded: {portfolio.name}")
        else:
            st.info("No saved portfolios found")
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    
    # Detect market from session state or portfolio
    current_market = st.session_state.get('market', 'US')
    default_rf = 6.5 if current_market == 'INDIA' else 4.5
    
    risk_free_rate = st.slider("Risk-free rate (%)", 0.0, 15.0, default_rf) / 100
    data_period = st.selectbox("Data period:", ["1y", "2y", "3y", "5y"], index=2)
    
    # Show market info
    if current_market == 'INDIA':
        st.caption("🇮🇳 Indian Market (NSE)")
        st.caption("Benchmark: Nifty 50")
    else:
        st.caption("🇺🇸 US Market")
        st.caption("Benchmark: S&P 500")

# Main content
st.markdown('<p class="main-header">AI Portfolio Risk Analyzer Pro</p>', unsafe_allow_html=True)

if st.session_state.portfolio is None:
    st.info("👈 **Get started:** Select or create a portfolio in the sidebar")
    
    # Show example
    st.markdown("### 🚀 Quick Start")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **1️⃣ Choose Portfolio**
        - Select an example portfolio
        - Or enter your own holdings
        """)
    
    with col2:
        st.markdown("""
        **2️⃣ Analyze Risk**
        - View risk metrics
        - Run Monte Carlo simulation
        """)
    
    with col3:
        st.markdown("""
        **3️⃣ Stress Test**
        - Historical crisis scenarios
        - Custom what-if analysis
        """)
    
    st.markdown("---")
    st.markdown("### 📊 Available Analysis")
    
    features = {
        "Risk Metrics": "VaR, CVaR, Sharpe, Sortino, Max Drawdown, Factor Analysis",
        "Monte Carlo": "10,000 path simulation with confidence intervals",
        "Optimization": "Efficient Frontier, Max Sharpe, Min Vol, Risk Parity",
        "Stress Tests": "2008 GFC, COVID-19, Dot-Com Crash, and 7 more historical crises",
        "Custom Scenarios": "Build your own market shock scenarios"
    }
    
    for feature, desc in features.items():
        st.markdown(f"**{feature}:** {desc}")

else:
    portfolio = st.session_state.portfolio
    
    # Fetch data if needed
    if st.session_state.prices is None:
        with st.spinner("Fetching market data..."):
            dm = DataManager()
            prices, source = dm.fetch_data(portfolio.tickers, period=data_period)
            st.session_state.prices = prices
            st.session_state.data_source = source.value
    
    prices = st.session_state.prices
    returns = prices.pct_change().dropna()
    
    # Calculate current weights
    dm = DataManager()
    current_prices = dm.get_current_prices(portfolio.tickers)
    pm = PortfolioManager()
    valuation = pm.calculate_current_value(portfolio, current_prices)
    
    # Get weights
    weights = np.array([h['weight'] for h in valuation['holdings']])
    
    # Initialize engines
    risk_engine = AdvancedRiskEngine(prices, risk_free_rate=risk_free_rate)
    optimizer = PortfolioOptimizer(returns, risk_free_rate=risk_free_rate)
    scenario_engine = ScenarioEngine(returns)
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "⚠️ Risk Analysis", 
        "📈 Optimization",
        "🔥 Stress Tests",
        "🎯 What-If"
    ])
    
    # ===== TAB 1: OVERVIEW =====
    with tab1:
        st.markdown(f"### Portfolio: {portfolio.name}")
        st.caption(f"Data source: {st.session_state.data_source} | Period: {data_period}")
        
        # Key metrics row
        metrics = risk_engine.full_analysis(weights)
        
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Value", f"${valuation['total_current']:,.0f}", 
                   f"{valuation['total_pnl_pct']:.1f}%")
        col2.metric("Expected Return", f"{metrics.expected_return*100:.1f}%")
        col3.metric("Volatility", f"{metrics.volatility*100:.1f}%")
        col4.metric("Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
        col5.metric("Max Drawdown", f"{metrics.max_drawdown*100:.1f}%")
        
        # Holdings and allocation
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 📋 Holdings")
            holdings_df = pd.DataFrame(valuation['holdings'])
            holdings_df = holdings_df[['ticker', 'shares', 'cost_basis', 'current_price', 
                                       'current_value', 'pnl', 'pnl_pct', 'weight']]
            holdings_df.columns = ['Ticker', 'Shares', 'Cost', 'Price', 'Value', 'P&L', 'P&L %', 'Weight']
            
            st.dataframe(
                holdings_df.style.format({
                    'Shares': '{:.1f}',
                    'Cost': '${:.2f}',
                    'Price': '${:.2f}',
                    'Value': '${:,.0f}',
                    'P&L': '${:,.0f}',
                    'P&L %': '{:.1f}%',
                    'Weight': '{:.1%}'
                }).background_gradient(subset=['P&L %'], cmap='RdYlGn', vmin=-50, vmax=50),
                use_container_width=True
            )
        
        with col2:
            st.markdown("#### 🥧 Allocation")
            fig_pie = px.pie(
                holdings_df, 
                values='Weight', 
                names='Ticker',
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_pie.update_layout(margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig_pie, use_container_width=True)
        
        # Performance chart
        st.markdown("#### 📈 Historical Performance")
        
        portfolio_values = (1 + (returns @ weights)).cumprod() * valuation['total_current']
        
        fig_perf = go.Figure()
        fig_perf.add_trace(go.Scatter(
            x=portfolio_values.index,
            y=portfolio_values.values,
            mode='lines',
            name='Portfolio',
            line=dict(color='#3b82f6', width=2)
        ))
        
        # Add individual assets (normalized)
        for ticker in portfolio.tickers:
            asset_values = (1 + returns[ticker]).cumprod()
            asset_values = asset_values / asset_values.iloc[0] * valuation['total_current']
            fig_perf.add_trace(go.Scatter(
                x=asset_values.index,
                y=asset_values.values,
                mode='lines',
                name=ticker,
                opacity=0.5,
                line=dict(width=1)
            ))
        
        fig_perf.update_layout(
            height=400,
            xaxis_title="Date",
            yaxis_title="Value ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=30, b=30)
        )
        st.plotly_chart(fig_perf, use_container_width=True)
    
    # ===== TAB 2: RISK ANALYSIS =====
    with tab2:
        st.markdown("### ⚠️ Advanced Risk Analysis")
        
        # Risk metrics cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 📊 Return Metrics")
            st.metric("Expected Return", f"{metrics.expected_return*100:.2f}%")
            st.metric("Sortino Ratio", f"{metrics.sortino_ratio:.3f}")
            if metrics.alpha:
                st.metric("Alpha (vs SPY)", f"{metrics.alpha*100:.2f}%")
            if metrics.beta:
                st.metric("Beta", f"{metrics.beta:.3f}")
        
        with col2:
            st.markdown("#### 📉 Risk Metrics")
            st.metric("Volatility", f"{metrics.volatility*100:.2f}%")
            st.metric("Max Drawdown", f"{metrics.max_drawdown*100:.2f}%")
            st.metric("Skewness", f"{metrics.skewness:.3f}")
            st.metric("Kurtosis", f"{metrics.kurtosis:.3f}")
        
        with col3:
            st.markdown("#### ⚠️ Value at Risk")
            st.metric("VaR (95%)", f"{metrics.var_95*100:.2f}% daily")
            st.metric("VaR (99%)", f"{metrics.var_99*100:.2f}% daily")
            st.metric("CVaR (95%)", f"{metrics.cvar_95*100:.2f}% daily")
            st.metric("CVaR (99%)", f"{metrics.cvar_99*100:.2f}% daily")
        
        st.markdown("---")
        
        # Monte Carlo Simulation
        st.markdown("#### 🎲 Monte Carlo Simulation")
        
        mc_horizon = st.slider("Simulation horizon (days):", 21, 504, 252)
        
        with st.spinner("Running 10,000 simulations..."):
            mc_result = risk_engine.monte_carlo_simulation(
                weights, 
                initial_value=valuation['total_current'],
                horizon_days=mc_horizon,
                n_simulations=10000
            )
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Plot simulation paths
            fig_mc = go.Figure()
            
            # Plot subset of paths
            for i in range(min(100, len(mc_result.paths))):
                fig_mc.add_trace(go.Scatter(
                    y=mc_result.paths[i],
                    mode='lines',
                    line=dict(width=0.5, color='lightblue'),
                    showlegend=False,
                    opacity=0.3
                ))
            
            # Add percentile lines
            percentiles = [5, 25, 50, 75, 95]
            colors = ['red', 'orange', 'green', 'orange', 'red']
            for p, c in zip(percentiles, colors):
                pct_values = np.percentile(mc_result.paths, p, axis=0)
                fig_mc.add_trace(go.Scatter(
                    y=pct_values,
                    mode='lines',
                    name=f'{p}th percentile',
                    line=dict(width=2, color=c)
                ))
            
            fig_mc.update_layout(
                title=f"Monte Carlo Simulation ({mc_horizon} days)",
                xaxis_title="Days",
                yaxis_title="Portfolio Value ($)",
                height=400
            )
            st.plotly_chart(fig_mc, use_container_width=True)
        
        with col2:
            st.markdown("**Simulation Results**")
            st.metric("Mean Final Value", f"${mc_result.mean_final:,.0f}")
            st.metric("Median Final Value", f"${mc_result.median_final:,.0f}")
            st.metric("5th Percentile", f"${mc_result.percentile_5:,.0f}")
            st.metric("95th Percentile", f"${mc_result.percentile_95:,.0f}")
            st.metric("Prob. of Loss", f"{mc_result.probability_loss*100:.1f}%")
            st.metric("Prob. Gain >20%", f"{mc_result.probability_gain_20pct*100:.1f}%")
        
        # Correlation heatmap
        st.markdown("---")
        st.markdown("#### 🔗 Correlation Matrix")
        
        corr_analysis = risk_engine.correlation_analysis()
        
        fig_corr = px.imshow(
            corr_analysis['correlation_matrix'],
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1
        )
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)
    
    # ===== TAB 3: OPTIMIZATION =====
    with tab3:
        st.markdown("### 📈 Portfolio Optimization")
        
        # Current vs Optimal comparison
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Current Portfolio")
            st.metric("Return", f"{metrics.expected_return*100:.2f}%")
            st.metric("Volatility", f"{metrics.volatility*100:.2f}%")
            st.metric("Sharpe", f"{metrics.sharpe_ratio:.3f}")
        
        # Calculate optimal portfolios
        with st.spinner("Optimizing..."):
            max_sharpe = optimizer.optimize_max_sharpe()
            min_vol = optimizer.optimize_min_volatility()
            risk_parity = optimizer.optimize_risk_parity()
        
        with col2:
            st.markdown("#### Max Sharpe Portfolio")
            st.metric("Return", f"{max_sharpe.expected_return*100:.2f}%")
            st.metric("Volatility", f"{max_sharpe.volatility*100:.2f}%")
            st.metric("Sharpe", f"{max_sharpe.sharpe_ratio:.3f}")
        
        with col3:
            st.markdown("#### Min Volatility Portfolio")
            st.metric("Return", f"{min_vol.expected_return*100:.2f}%")
            st.metric("Volatility", f"{min_vol.volatility*100:.2f}%")
            st.metric("Sharpe", f"{min_vol.sharpe_ratio:.3f}")
        
        st.markdown("---")
        
        # Efficient Frontier
        st.markdown("#### 📊 Efficient Frontier")
        
        with st.spinner("Calculating efficient frontier..."):
            ef = optimizer.calculate_efficient_frontier(n_portfolios=50)
            rand_ret, rand_vol, rand_sharpe, _ = optimizer.generate_random_portfolios(3000)
        
        fig_ef = go.Figure()
        
        # Random portfolios
        fig_ef.add_trace(go.Scatter(
            x=rand_vol * 100,
            y=rand_ret * 100,
            mode='markers',
            marker=dict(
                size=4,
                color=rand_sharpe,
                colorscale='Viridis',
                colorbar=dict(title='Sharpe'),
                opacity=0.5
            ),
            name='Random Portfolios'
        ))
        
        # Efficient frontier
        fig_ef.add_trace(go.Scatter(
            x=ef.volatilities * 100,
            y=ef.returns * 100,
            mode='lines',
            name='Efficient Frontier',
            line=dict(color='red', width=3)
        ))
        
        # Special portfolios
        fig_ef.add_trace(go.Scatter(
            x=[metrics.volatility * 100],
            y=[metrics.expected_return * 100],
            mode='markers',
            marker=dict(size=15, symbol='star', color='yellow', line=dict(width=2, color='black')),
            name='Current Portfolio'
        ))
        
        fig_ef.add_trace(go.Scatter(
            x=[max_sharpe.volatility * 100],
            y=[max_sharpe.expected_return * 100],
            mode='markers',
            marker=dict(size=15, symbol='diamond', color='green', line=dict(width=2, color='black')),
            name='Max Sharpe'
        ))
        
        fig_ef.add_trace(go.Scatter(
            x=[min_vol.volatility * 100],
            y=[min_vol.expected_return * 100],
            mode='markers',
            marker=dict(size=15, symbol='square', color='blue', line=dict(width=2, color='black')),
            name='Min Volatility'
        ))
        
        fig_ef.update_layout(
            height=500,
            xaxis_title="Volatility (%)",
            yaxis_title="Expected Return (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig_ef, use_container_width=True)
        
        # Optimal weights comparison
        st.markdown("#### 📋 Optimal Allocations")
        
        alloc_df = pd.DataFrame({
            'Current': weights,
            'Max Sharpe': max_sharpe.weights,
            'Min Vol': min_vol.weights,
            'Risk Parity': risk_parity.weights
        }, index=portfolio.tickers)
        
        st.dataframe(
            alloc_df.style.format('{:.1%}').background_gradient(cmap='Blues'),
            use_container_width=True
        )
    
    # ===== TAB 4: STRESS TESTS =====
    with tab4:
        st.markdown("### 🔥 Historical Stress Tests")
        st.caption("How would your portfolio perform during major market crises?")
        
        # Run all historical scenarios
        with st.spinner("Running stress tests..."):
            stress_results = scenario_engine.run_all_historical_crises(weights)
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Worst Case", stress_results.scenarios[stress_results.worst_case].scenario_name)
        col2.metric("Average Drawdown", f"{stress_results.average_drawdown*100:.1f}%")
        col3.metric("Best Case", stress_results.scenarios[stress_results.best_case].scenario_name)
        
        # Stress test results table
        st.markdown("#### 📊 Crisis Impact Analysis")
        
        results_data = []
        for name, result in stress_results.scenarios.items():
            results_data.append({
                'Crisis': result.scenario_name,
                'Portfolio Return': result.portfolio_return * 100,
                'Max Drawdown': result.max_drawdown * 100,
                'Recovery (days)': result.recovery_days if result.recovery_days else 'N/A',
                'Description': result.description[:50] + '...'
            })
        
        results_df = pd.DataFrame(results_data)
        
        st.dataframe(
            results_df.style.format({
                'Portfolio Return': '{:.1f}%',
                'Max Drawdown': '{:.1f}%'
            }).background_gradient(subset=['Portfolio Return'], cmap='RdYlGn', vmin=-60, vmax=10),
            use_container_width=True
        )
        
        # Bar chart
        fig_stress = go.Figure()
        
        fig_stress.add_trace(go.Bar(
            x=[r['Crisis'] for r in results_data],
            y=[r['Portfolio Return'] for r in results_data],
            marker_color=['red' if r['Portfolio Return'] < 0 else 'green' for r in results_data]
        ))
        
        fig_stress.update_layout(
            title="Portfolio Return by Crisis Scenario",
            xaxis_title="Crisis",
            yaxis_title="Return (%)",
            height=400
        )
        st.plotly_chart(fig_stress, use_container_width=True)
        
        # Scenario templates
        st.markdown("---")
        st.markdown("#### 🎯 Hypothetical Scenarios")
        
        template_results = []
        for template_name in scenario_engine.SCENARIO_TEMPLATES:
            result = scenario_engine.run_template_scenario(template_name, weights)
            template_results.append({
                'Scenario': result.scenario_name,
                'Portfolio Return': result.portfolio_return * 100,
                'Description': result.description
            })
        
        template_df = pd.DataFrame(template_results)
        st.dataframe(
            template_df.style.format({'Portfolio Return': '{:.1f}%'})
            .background_gradient(subset=['Portfolio Return'], cmap='RdYlGn', vmin=-40, vmax=30),
            use_container_width=True
        )
    
    # ===== TAB 5: WHAT-IF =====
    with tab5:
        st.markdown("### 🎯 What-If Analysis")
        st.caption("Adjust your portfolio and see the impact in real-time")
        
        # Weight sliders
        st.markdown("#### 📊 Adjust Weights")
        
        new_weights = []
        cols = st.columns(min(len(portfolio.tickers), 4))
        
        for i, ticker in enumerate(portfolio.tickers):
            with cols[i % len(cols)]:
                new_weight = st.slider(
                    ticker,
                    0.0, 1.0,
                    float(weights[i]),
                    0.01,
                    key=f"whatif_{ticker}"
                )
                new_weights.append(new_weight)
        
        # Normalize weights
        total_weight = sum(new_weights)
        if total_weight > 0:
            new_weights = np.array([w / total_weight for w in new_weights])
        else:
            new_weights = weights
        
        # Calculate new metrics
        new_metrics = risk_engine.full_analysis(new_weights)
        
        # Comparison
        st.markdown("#### 📊 Impact Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Current Portfolio**")
            st.write(f"Return: {metrics.expected_return*100:.2f}%")
            st.write(f"Volatility: {metrics.volatility*100:.2f}%")
            st.write(f"Sharpe: {metrics.sharpe_ratio:.3f}")
            st.write(f"Max DD: {metrics.max_drawdown*100:.2f}%")
        
        with col2:
            st.markdown("**Adjusted Portfolio**")
            st.write(f"Return: {new_metrics.expected_return*100:.2f}%")
            st.write(f"Volatility: {new_metrics.volatility*100:.2f}%")
            st.write(f"Sharpe: {new_metrics.sharpe_ratio:.3f}")
            st.write(f"Max DD: {new_metrics.max_drawdown*100:.2f}%")
        
        with col3:
            st.markdown("**Change**")
            delta_ret = new_metrics.expected_return - metrics.expected_return
            delta_vol = new_metrics.volatility - metrics.volatility
            delta_sharpe = new_metrics.sharpe_ratio - metrics.sharpe_ratio
            
            st.write(f"Return: {'+' if delta_ret >= 0 else ''}{delta_ret*100:.2f}%")
            st.write(f"Volatility: {'+' if delta_vol >= 0 else ''}{delta_vol*100:.2f}%")
            st.write(f"Sharpe: {'+' if delta_sharpe >= 0 else ''}{delta_sharpe:.3f}")
        
        # Custom scenario builder
        st.markdown("---")
        st.markdown("#### 🛠️ Custom Scenario Builder")
        
        st.markdown("Define market shocks for each asset:")
        
        custom_shocks = {}
        shock_cols = st.columns(min(len(portfolio.tickers), 4))
        
        for i, ticker in enumerate(portfolio.tickers):
            with shock_cols[i % len(shock_cols)]:
                shock = st.slider(
                    f"{ticker} shock (%)",
                    -80, 80, 0, 5,
                    key=f"shock_{ticker}"
                )
                custom_shocks[ticker] = shock / 100
        
        if st.button("Run Custom Scenario"):
            custom_result = scenario_engine.run_custom_scenario(
                scenario_name="Custom Scenario",
                asset_shocks=custom_shocks,
                weights=new_weights,
                description="User-defined market shock"
            )
            
            st.markdown("#### 📊 Custom Scenario Results")
            col1, col2, col3 = st.columns(3)
            col1.metric("Portfolio Return", f"{custom_result.portfolio_return*100:.1f}%")
            col2.metric("Max Drawdown", f"{custom_result.max_drawdown*100:.1f}%")
            col3.metric("Est. Volatility", f"{custom_result.portfolio_volatility*100:.1f}%")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>
    <strong>AI Portfolio Risk Analyzer Pro v2.0</strong><br>
    Built with Streamlit • Powered by quantitative finance
</div>
""", unsafe_allow_html=True)
