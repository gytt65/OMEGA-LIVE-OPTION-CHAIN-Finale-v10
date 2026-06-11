# OMEGA / OMEGA NOVA Repository Whitepaper

Audit date: 2026-06-03  
Repository root: `/Users/caaniketh/Documents/Saved models/OMEGA with live option chain`  
Primary application: `opmAI_app.py`  
Primary domain: Indian index options pricing, simulation, paper trading, validation, and education

## Executive Summary

OMEGA is a Python-based quantitative finance research and simulation platform for Indian options markets, with the strongest focus on NSE index options such as Nifty 50, Bank Nifty, Fin Nifty, Midcap Select, Sensex, and Bankex. The repository combines an interactive Streamlit dashboard, live and historical market-data ingestion, multiple option-pricing engines, machine-learning correction layers, volatility-surface tooling, AI-assisted market interpretation, paper trading, strategy payoff visualization, and validation/backtesting infrastructure.

The repository is best understood as a broad quantitative trading workbench rather than a conventional web application. It does not contain a modern SaaS backend, user-authentication system, cloud database schema, or multi-tenant service layer. Instead, it uses Streamlit for the user interface, local files for persistence, broker/public APIs for data acquisition, NumPy/SciPy/pandas for quantitative computation, Plotly for visualization, SQLite for selected local memory stores, joblib for model artifacts, and pytest for validation.

The project attempts to solve a real problem: retail and semi-professional options traders often rely on raw option-chain screens, directional opinions, or basic Black-Scholes calculators without understanding fair value, implied-volatility structure, liquidity, execution costs, Greeks, dealer positioning, or model uncertainty. OMEGA addresses this by creating a decision-support and education environment where users can inspect option-chain data, estimate fair values, detect mispricing, run single-contract and chain-level scans, build strategies, paper trade ideas, evaluate payoff and risk, and backtest or validate model behavior.

## Repository Purpose

The repository aims to provide:

1. A live options analytics dashboard for Indian derivatives.
2. A multi-model option-pricing laboratory.
3. A paper-trading and strategy-simulation environment.
4. A historical-learning pipeline for expired option data.
5. A model-validation and promotion framework.
6. An educational system for understanding quantitative options workflows.
7. An experimental research platform for frontier pricing ideas such as rough volatility, Hawkes jumps, PINN surfaces, Neural J-SDE, KAN correction, and deep hedging.

The system is not limited to one pricing model. It contains layered model families:

- Baseline pricing: Black-Scholes-Merton and related analytical methods.
- NIRV: India-specific regime-volatility pricing.
- OMEGA: NIRV plus ML residual correction, anomaly detection, sentiment, behavioral context, and learning.
- OMEGA 2.0: Execution/actionability-oriented surface and decision layer.
- NOVA: Unified frontier pipeline combining surface completion, PINN surface, Hawkes jumps, Neural J-SDE, KAN correction, ensemble pricing, conformal intervals, and deep hedging hooks.

## High-Level Architecture

```mermaid
flowchart TD
    A["Broker/Public Data Sources"] --> B["Data Fetching and Normalization"]
    B --> C["Shared Market State"]
    C --> D["NIRV Pricing Core"]
    C --> E["OMEGA ML/AI Layer"]
    C --> F["OMEGA 2.0 Execution Layer"]
    C --> G["NOVA Unified Pipeline"]
    D --> H["Streamlit Dashboard"]
    E --> H
    F --> H
    G --> H
    H --> I["Paper Trading / Strategy Builder"]
    H --> J["Charts / Greeks / Scanners"]
    B --> K["Historical Learning"]
    K --> L["Backtesting and Production Validator"]
    L --> M["Model Artifacts / Reports"]
    E --> N["Prediction Tracker"]
    N --> K
```

The architecture can be read in five layers:

1. Data layer: Upstox, NSE public APIs, NSE/BhavCopy, Dhan, CSV imports, Angel One hooks.
2. State layer: Streamlit session state and `MarketState` carry spot, VIX, flows, PCR, technicals, option-chain context, GEX, and mispricing history.
3. Quant/model layer: NIRV, OMEGA, OMEGA 2.0, NOVA, and supporting mathematical engines.
4. Product/workflow layer: dashboard tabs, scanners, strategy builder, paper trade, journal, alerts, AI assistant, export.
5. Validation layer: historical learning, backtester, production validator, golden snapshots, eval scripts, pytest suite.

## Repository Structure

### Root-Level Source Files

- `opmAI_app.py`: Main Streamlit dashboard and largest orchestration file. It contains UI tabs, sidebar controls, broker integrations, Streamlit state, live chain handling, AI assistants, analytics, paper workflows, backtesting views, and many pricing helpers.
- `nirv_model.py`: NIRV pricing model, including India-specific feature extraction, regime detection, volatility surface, Heston/jump diffusion pricer, confidence engine, Greeks, and chain scanning.
- `omega_model.py`: OMEGA orchestrator layered on NIRV. Adds runtime modes, factor registry, ML residual correction, anomaly detection, sentiment, behavioral engine, prediction tracking, trade-plan generation, and research gates.
- `omega2_model.py`: OMEGA 2.0 model focused on fair-value adjustment, structural bias, confidence bands, actionability, chain scanning, and decision matrix state.
- `omega2_execution_engine.py`: Execution-oriented OMEGA 2.0 decision engine, including chain context, gamma/GEX structure, structural-break score, hold decisions, and action matrix.
- `unified_pipeline.py`: NOVA unified pricing pipeline. Wires SGM surface completion, PINN surface, Hawkes jumps, Neural J-SDE, KAN correction, Heston COS, ensemble pricing, conformal intervals, deep hedging, shadow feedback, and persistence.
- `quant_engine.py`: Broad quantitative toolbox including SABR, GJR-GARCH, Heston COS, EM/Hawkes jumps, ML signal pipeline, HMM regime detector, LSM, Kelly sizing, Bayesian confidence, GEX, adaptive PDE, macro features, arbitrage scanners, execution, Levy process, contagion, neural SDE, and copula tools.
- `backtester.py`: Synthetic and real-data market generator, canonical market rows, pricing validation, strategy validation, production promotion gates, artifacts, and reports.
- `historical_learning.py`: Pulls expired option history, engineers features, computes labels, evaluates walk-forward metrics, and trains/updates OMEGA ML correctors.
- `data_providers.py`: Multi-source historical provider interface and implementations for Upstox, NSE India API, NSE BhavCopy, Dhan, CSV, and source aggregation.
- `upstox_api_clients.py`: Upstox API client with environment loading, validation, retries, v2/v3 endpoints, market quote, historical candles, option Greeks, market status, and websocket URL helper.
- `paper_portfolio.py`: Local paper portfolio state, order ticket drafts, margin preview, schema versioning, migration, open/closed positions, and workspace persistence.
- `paper_trade_ui.py`: Paper trading Streamlit UI helpers for basket legs, scan selection, ticket drafts, payoff charts, risk zoom, open positions, closed trades, weekly review, and settings.
- `options_strategies_ui.py`: Options strategy catalog, filtering, strategy templates, quick-build payloads, preview and payoff calculations.
- `omega_features.py`: Feature flags and runtime profiles used to enable or disable experimental model paths.

### Frontier Quant Modules

- `arbfree_surface.py`: Arbitrage-free volatility surface state, slice fitting, diagnostics, interpolation, butterfly repair.
- `essvi_surface.py`: eSSVI surface fitting, parameter estimation, liquidity weighting, intervals, diagnostics.
- `svi_fixed_point.py`: Fixed-point SVI warm-start helper.
- `sgm_surface.py`: Score-based surface completion for sparse implied-volatility surfaces.
- `pinn_vol_surface.py`: RBF/PINN-style volatility surface with butterfly, calendar, smoothness, Dupire, and martingale losses.
- `hawkes_jump.py`: Hawkes process and Hawkes jump estimator.
- `neural_jsde.py`: Neural jump-SDE pricing and calibration.
- `kan_corrector.py`: Kolmogorov-Arnold Network residual correction with B-spline basis.
- `deep_hedging.py`: Deep hedging network, BSM delta/price fallback, training, diagnostics.
- `ensemble_pricer.py`: Adaptive ensemble pricer with model registration, weighted prediction, and online update.
- `pricer_router.py`: Tiered pricer router plus rough Bergomi pricer.
- `heston_cos.py`: Standalone Heston COS pricer, chain pricing, calibration, Greeks, implied volatility.
- `iv_solver.py`: Implied-volatility solver based on normalized Black formula and Householder iteration.
- `model_free_variance.py`: Model-free variance and VIX-style 30-day variance calculations.
- `vrp_state.py`: Model-free variance risk premium state and Heston parameter adjustments.
- `vrr_state.py`: Variance-risk-ratio state filter.
- `surface_checks.py`: Butterfly/calendar/call-price arbitrage checks.
- `surface_shock.py`: Surface shock sampling and application.
- `india_vix_synth.py`: Synthetic India VIX computation from option chains.
- `path_signatures.py`: Path signature extraction from spot, VIX, and PCR histories.

### India Market and Behavioral Modules

- `market_conventions.py`: Trading minutes, time-to-expiry, index option classification, European option routing.
- `nse_specs.py`: Contract specs, expiry dates, lot sizes, tick sizes, and time-to-expiry minutes.
- `structural_frictions.py`: STT exercise distortion, seller margin premium, overnight gap risk.
- `behavioral_agents.py`: Retail lottery wing inflation and institutional hedging skew.
- `behavioral_state_engine.py`: Sentiment, lottery demand, limits-to-arbitrage, dealer-flow state.
- `martingale_optimal_transport.py`: Martingale optimal transport bounds for target payoffs.
- `cross_exchange_validator.py`: Cross-exchange validation support for comparing NSE/BSE-like contexts.

### AI Council

- `ai_council/orchestrator.py`: Multi-agent council orchestration, disagreement, priors, forecasts, quality gates, reliability updates.
- `ai_council/agents.py`: Persona agents, default senate profiles, critique/opinion generation.
- `ai_council/providers.py`: Gemini, Perplexity, OpenAI, Anthropic JSON provider wrappers, routing policy, citation extraction.
- `ai_council/model_bridge.py`: Reads OMEGA/NIRV/NOVA outputs and evaluates model health.
- `ai_council/event_ingestion.py`: News/corporate event normalization, event shocks, staleness, watchlist terms.
- `ai_council/worker.py`: Background cycle worker, event trigger logic, latest/recent verdicts.
- `ai_council/alerts.py`: Telegram/local alert publishing.
- `ai_council/memory_store.py`: SQLite persistence for cycles, reliability, provider reliability, evidence quality, and outcomes.

### Production and Evaluation

- `prod/paper_trader.py`: More formal paper trading log, reconciled trades, gate checks, and fill gap series.
- `prod/safeguards.py`: Shadow mode, VIX kill switch, daily P&L stop, max drawdown stop, rolling Sharpe stop, safeguard suite.
- `eval/run.py`: Snapshot evaluation harness.
- `eval/metrics.py`: RMSE, IV RMSE, arbitrage violation counts, surface stability.
- `eval/cost_model.py`: India options cost model, STT/exchange charges, slippage.
- `eval/exec_aligned_reference.py`: Execution-aligned reference backtest schedule and model-price reconciliation.
- `eval/real_data_validation.py`: Historical validator with expiry cycles, spot/contract candle fetch, NIRV pricing, P&L fill, windows, persistence.

### Scripts and Benchmarks

- `scripts/backfill_bhavcopy.py`: BhavCopy backfill.
- `scripts/run_full_validation.py`, `scripts/run_filtered_validation.py`: Validation runs.
- `scripts/exec_aligned_validation.py`: Execution-aligned validation.
- `scripts/regenerate_snapshots.py`: Golden snapshot regeneration.
- `scripts/generate_whitepaper_figures.py`: Figure generation.
- `scripts/render_markdown_pdf.py`: Markdown-to-PDF rendering.
- `scripts/paper_trade.py`: Paper trading script.
- `scripts/hifi_spot_check.py`: High-fidelity spot check.
- `bench/bench_pricing.py`: Pricing benchmark.

### Documentation and Artifacts

The repository includes extensive Markdown and PDF documentation:

- `README.md`, `README_new.md`, `CLAUDE.md`, `CHANGELOG.md`.
- `docs/OMEGA_NIRV_WHITEPAPER.md`, `docs/OMEGA_Explanation_Report.md`, `docs/OMEGA_TEXTBOOK_CHAPTERS_1_TO_12.md`.
- `docs/NOVA_TRAINING_GUIDE.md`, `docs/NOVA_UI_TRAINING_GUIDE.md`.
- `docs/validation_protocol.md`, `docs/empirical_validation_plan.md`, `docs/Models_Backtesting_rules.md`.
- `docs/model_rankings.md`, `docs/model_rankings_definitive.md`, `docs/tab_model_evaluation.md`.
- `PRODUCTION_AUDIT_REPORT.md`, `EXECUTION_ALIGNED_AUDIT.md`, `PROJECT_POSITIONING_AUDIT.md`.

Runtime and generated data appear under `omega_data/`, `trading_data/`, and `logs/`. These include joblib model artifacts, pending samples, BhavCopy cache, validation outputs, paper-trading state, SQLite databases, and logs.

## Data Flow

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit UI
    participant Fetch as Data Fetchers
    participant State as Session/Market State
    participant Model as Pricing Models
    participant Paper as Paper Portfolio
    participant Eval as Validation/Backtest

    User->>UI: Select instrument, expiry, model, scan/profile inputs
    UI->>Fetch: Request option chain, quotes, VIX, candles
    Fetch->>State: Normalize and store source-labeled data
    UI->>Model: Price option or scan chain
    Model->>UI: Fair value, signal, Greeks, confidence, diagnostics
    UI->>Paper: Stage ticket or submit paper basket
    Paper->>State: Persist JSON position/order state
    State->>Eval: Feed historical learning/backtest workflows
    Eval->>UI: Validation metrics, artifacts, promotion verdicts
```

Key data sources:

- Upstox API: live and historical option data, market status, option Greeks, market quotes.
- NSE public option-chain endpoints: unauthenticated fallback for selected indices/equities.
- NSE BhavCopy: historical daily F&O audit/fallback data.
- Dhan API: optional historical data provider.
- CSV/Kaggle import: offline data path.
- Angel One SmartAPI: historical, market feed, trading, and publisher hooks.
- AI providers: Gemini, Perplexity, OpenAI, Anthropic for sentiment, assistant, and AI Council flows.

## Primary Application Tabs

The main Streamlit application declares 23 top-level tabs:

1. Dashboard
2. Analyzer
3. Strategy Builder
4. Options Strategies
5. Scanner
6. Multi-Expiry
7. American Pricer
8. TVR Model
9. NIRV Model
10. OMEGA
11. OMEGA 2.0
12. NOVA Architecture
13. Paper Trade
14. Positions
15. Journal
16. Alerts
17. Events
18. IV Analysis
19. AI Assistant
20. AI Picks
21. Backtest
22. Predictive
23. Export

### Nested Tab Groups

- Connection sidebar: Upstox, Telegram, Settings.
- Analyzer chart tabs: Vol Skew, OI Analysis, Payoff, Stress Test, Sensitivity.
- Scanner tabs: Full Scan, Mispriced, Unusual Activity, Greeks Focus, Summary.
- Multi-expiry result tabs: Best Buys, Overpriced, Term Structure, Arbitrage, By Expiry, Options Flow, AI Analysis.
- TVR visualization tabs: Price vs Spot, Exercise Boundary, Regime Comparison, 3D Surface, Convergence, Model Comparison.
- NIRV chain result tabs: All, BUY Only, SELL Only, Top Profit Prob.
- OMEGA tabs: Live Chain, Chain Scanner, Manual Input, Learning Dashboard.
- Paper trade tabs: Open Positions, Closed Trades, Weekly Review, Portfolio Settings.
- Positions tabs: Portfolio Monitor, Add Position.
- Journal tabs: Statistics, All Trades, Log Trade.
- Alerts tabs: Active Alerts, Create Alert, Triggered.
- AI Picks tabs: Scan Stocks & Indices, Analyze Current Stock, Budget Options, Sector Outlook, Stock News, Predictive Analysis, Data Sources.
- AI Picks index result tabs: All, BUY, SELL, Top PoP.
- Predictive pattern tabs: Trend, Candlesticks, Chart Patterns, Cycles, Predictions.
- Backtest tabs: Snapshot Backtest, Pro Backtest Engine, Production Validator.
- Snapshot backtest tabs: Run Backtest, Results & Scorecard, Historical Accuracy.
- Backtest chart tabs: Equity Curve, Spot Path, Risk Comparison, Drawdown, Daily P&L, Cumulative P&L.
- Export tabs: Trade Report, Portfolio Export, Signals Log, Backtest.
- Separate OMEGA 2.0 component tabs: Live Chain Assistant, Chain Scanner, Manual Evaluator.

## Important UI Parameters

### Runtime and Feature Flags

Sidebar controls include:

- Runtime profiles: Baseline, MacBook Profile, Max Accuracy, Max Results.
- Tiered CPU budget in ms per option.
- Strict Live Data mode.
- Emergency Kill Switch.
- Baseline-Only Mode.
- Feature flags: NSE Contract Specs, NSE VIX Engine, Tail-Corrected Variance, eSSVI Surface, SVI Fixed-Point Warmstart, Model-Free VRP, Tiered Pricer, Conformal Intervals, Liquidity Weighting, Interval Loss, Staleness Features, Enhanced Ranking, Improved VIX Estimator, Static No-Arb Neural Enforcement, Research High-Conviction, OOS Reliability Gate, OMEGA Timestamp-Missing Feature, OMEGA Urgency Predictor, OMEGA Drift Guard, NOVA BSE Cross-Exchange Validation, NOVA Shadow Feedback Loop.

### Historical Learning Parameters

Historical learning sidebar controls include:

- Underlying instrument key.
- From date and to date.
- Candle interval.
- Contract selection mode.
- ATM plus/minus strike count.
- Top-N contracts.
- API throttle seconds per request.
- Fast mode.
- Max rows for pricing labels.
- Auto pull all expiries in range.
- Max expiries.
- Max contracts per expiry.
- Max pages per expiry.
- Bootstrap samples.
- Walk-forward splits.
- Pull & Learn execution button.

### Upstox / Telegram / Settings Parameters

Connection controls include:

- Upstox API key, secret, redirect URI, authorization code, direct token, connect/disconnect.
- Telegram bot token and chat ID.
- Portfolio value.
- Max risk per trade.
- 52-week IV high and low.
- Default target and stop loss.
- AI provider selection.
- Asset type, index/sector/stock selection, expiry loading, option-chain fetch, strike/type/lots, auto-refresh.

### NIRV Model Parameters

NIRV tab inputs include:

- Spot price.
- Strike price.
- Days to expiry.
- Option type.
- Market price.
- Bid and ask.
- India VIX.
- FII net flow.
- DII net flow.
- Days to RBI policy.
- PCR.
- INR/USD 30-day volatility.
- Volume/OI ratio.
- Risk-free rate.
- Dividend yield.
- Lot size.
- Auto-fetch all live data.
- Scan profile.
- Include deep OTM.
- Moneyness range.
- Price single option.
- Scan option chain.

### OMEGA Parameters

OMEGA tab inputs include:

- Auto-fetch underlying, strike, option type.
- Live chain toggle.
- Auto refresh toggle and refresh seconds.
- Strikes around ATM.
- OMEGA overlay run/clear.
- Chain scanner profile.
- Deep OTM toggle.
- Moneyness range.
- Manual spot, strike, market price, VIX, DTE, type, bid, ask, volume/OI ratio.
- Prediction ID and actual return for learning feedback.

### OMEGA 2.0 Parameters

OMEGA 2.0 UI inputs include:

- Underlying.
- Strike.
- Type.
- Auto-fetch run button.
- Live overlay visible strikes each side.
- Overlay profile.
- Chain scan profile.
- Include deep OTM.
- Minimum and maximum K/S moneyness.
- Manual spot, strike, market price, observed IV, DTE, type, bid, ask, open interest, volume.

### NOVA Parameters

NOVA tab actions include:

- Run Full NOVA Pipeline.
- Calibrate and Train NOVA Models Now.
- Uses available market state, historical report artifacts, pipeline components, and feature flags rather than exposing every low-level pipeline parameter directly in the UI.

### American and TVR Pricer Parameters

American pricer inputs include spot, strike, DTE, option type, implied volatility, risk-free rate, dividend yield, market price, bid, ask, and control-variate toggle.

TVR model inputs include spot, strike, DTE, IV, risk-free rate, dividend yield, option type, exercise style, India VIX, number of regimes, jump intensity, mean jump size, jump volatility, temporal regularization, spatial regularization, grid size, historical jump calibration toggle, Richardson extrapolation toggle, and calculate action.

### Scanner and Multi-Expiry Parameters

Scanner controls include option type, moneyness, minimum liquidity score, maximum spread, minimum OI, minimum volume, IV range, mispricing threshold, volume/OI threshold, OI-change threshold, sort order, full scan, unusual activity detection, and display columns.

Multi-expiry controls include underlying, minimum mispricing, minimum liquidity, dividend yield, scan range profile, deep OTM toggle, moneyness range, all-expiry scan, type filter, expiry filter, minimum premium, AI scan analysis, and options-flow analysis.

### Paper Trade Parameters

Paper trading controls include refresh live prices, auto-refresh, refresh interval, close price, lots to close, intent, lots, add to basket, clear basket, submit basket, and reset paper portfolio.

### Options Strategies Parameters

Options strategy controls include quick-choice selector, quick build, ticker/underlying, expiration horizon, goal filters, outlook filters, market condition filters, skill level filters, trading style filters, search, sort, selected strategy, quick-build lots, and quick-build strategy.

### AI and AI Picks Parameters

AI controls include Gemini key/model, Perplexity key/model, reset chats, quick scan, validate data, full analysis, risk check, suggest strategy, market outlook, explain signal, trade plan, Greeks explanation, weekly outlook, real-time news, FII/DII activity, opportunity finding, chat send, idea evaluation, and arbitrary analysis.

AI Picks controls include quick V3 technical scan instrument, asset type, selected index, days to expiry, India VIX, NIRV index scan, sector filter, max stocks to scan, top-N results, budget capital, risk tolerance, sector/news/prediction symbols, historical days, pattern lookback, and advanced pattern analysis.

### Backtest and Production Validator Parameters

Backtest controls include underlying, India VIX, models to compare, expired expiry selection, strikes to test, evaluation days before expiry, simulation source, capital, trading days, date range, random seed, data-source toggles, stop loss, target profit, max hold, max positions, signal threshold, learning-pool save/retrain/rollback/health, and model selection.

Production validator controls include start/end date, replay interval, capital, pricing models, candidate model, mispricing threshold, audit tolerance, paper gap tolerance, data-source toggles, reconciled paper trades, average paper gap, controlled live pilot trades, live pilot risk checkbox, build high-fidelity backtest, and load existing artifact.

## Core Model API Inventory

This section lists the principal functions and methods exposed by the model layer. Line numbers are from the repository at audit time.

### OMEGA Model (`omega_model.py`)

- `RuntimeMode`: `NIRV_ONLY`, `OMEGA_MINI`, `OMEGA_FULL`.
- `FactorRegistry`: `get_all_factors`, `get_by_group`, `get_auto_fetchable`, `get_manual_factors`, `get_missing_prompt`.
- `OMEGAOutput`: `__init__(**kwargs)`, `to_dict`.
- `FeatureFactory`: `get_feature_names`, `extract(market_data)`, `to_array(features)`.
- `MLPricingCorrector`: `__init__(model_path)`, `_current_feature_schema`, `_pending_samples_path`, `_clear_pending_samples`, `_remove_pending_samples_file`, `_schema_matches_payload`, `_save_pending_samples`, `_load_pending_samples`, `_sync_quote_aliases`, `_empty_on_schema_mismatch`, `_make_model`, `_adaptive_cap`, `_regime_name_from_features`, `_predict_single_model`, `_interval_components`, `_predict_interval_for_mode`, `_train_single_model`, `_load_model`, `refresh_artifact_status`, `_save_model`, `predict_quote_correction`, `predict_markout_correction`, `predict_correction`, `predict_urgency`, `check_drift`, `predict_correction_with_interval`, `add_sample`, `_train`, `get_feature_importance`.
- `EfficiencyHunter`: `__init__`, `score(features, ce_price, pe_price, market_spot)`, `update(features)`.
- `SentimentIntelligence`: `analyse(gemini_resp, perplexity_resp, headlines)`, `_score_text_llm`, `_score_text_keywords`, `_score_headlines_weighted`, `build_prompt`.
- `BehavioralEngine`: `__init__`, `_load`, `_save`, `predict`, `_get_historical_accuracy`, `_get_recent_observations`, `add_observation`, `build_prompt`.
- `PredictionTracker`: `__init__`, `_load`, `refresh_from_disk`, `_save`, `record`, `record_outcome`, `_recalc`, `get_performance`, `get_recent_outcomes`, `get_training_pairs`, `_regime_from_features`, `_signed_return_pct`, `_accuracy_for_records`, `_build_reliability_records`, `get_reliability_gate_decision`.
- `TradePlanGenerator`: `generate(omega_out, spot, lot_size, capital)`.
- `ProspectTheoryKernel`: `__init__`, `prelec_weight`, `prospect_value`, `compute_behavioral_edge`.
- `DispositionFlowPredictor`: `predict`.
- `OMEGAModel`: `__init__(nirv_model, data_dir, mode)`, `price_option(spot, strike, T, r, q, option_type, market_price, india_vix, fii_net_flow, dii_net_flow, days_to_rbi, pcr_oi, returns_30d, inr_usd_vol, hv_30d, iv_rank, iv_percentile, rsi, macd_signal, bb_position, atr_pct, bid, ask, volume_oi_ratio, sentiment_data, behavioral_context, is_live_data, **kwargs)`, `_enhanced_signal`, `_research_conviction_score_10`, `_apply_oos_reliability_gate`, `generate_trade_plan`, `learn_from_outcome`, `get_status`, `scan_chain`.
- `EventRiskPricer`: `decompose`, `theta_profile_across_event`.
- `BehavioralLiquidityFeedback`: `compute_feedback`.
- `ShadowHedger`: `__init__`, `add_trade`, `get_performance`.

### NIRV Model (`nirv_model.py`)

- `IndiaFeatureEngine`: `__init__`, `_vix_norm_params`, `compute_features(india_vix, fii_net_flow, dii_net_flow, days_to_expiry, days_to_rbi, pcr_oi, inr_usd_vol, **kwargs)`.
- `RegimeDetector`: `__init__`, `_vix_norm_params`, `_register_route_use`, `update_route_outcome`, `get_route_stats`, `route_quality_weight`, `train_hmm`, `detect_regime`.
- `VolatilitySurface`: `__init__`, `_get_parametric_iv`, `get_implied_vol`, `_ensure_arb_surface`, `calibrate_to_market`, `check_calendar_arbitrage`.
- `HestonJumpDiffusionPricer`: `__init__(n_paths, n_steps, use_sobol, seed)`, `_bsm_price`, `price`, `compute_pathwise_greeks`.
- `BayesianConfidenceEngine`: `__init__(n_bootstrap)`, `compute_profit_probability`.
- `GreeksCalculator`: `compute`.
- `MispricingSignal`: `__init__(mispricing_threshold)`, `generate_signal`.
- `FractionalBrownianMotion`: `generate_paths`, `price_adjustment_factor`.
- `EntropyEnsemble`: `shannon_entropy`, `combine`.
- `NIRVModel`: `__init__(n_paths, n_bootstrap)`, `price_option(spot, strike, T, r, q, option_type, market_price, india_vix, fii_net_flow, dii_net_flow, days_to_rbi, pcr_oi, returns_30d, inr_usd_vol, **kwargs)`, `record_regime_route_outcome`, `scan_chain`.

### Quant Engine (`quant_engine.py`)

- `DynamicSABR`: `__init__`, `_sabr_vol`, `calibrate_slice`, `get_vol`, `adaptive_blend_weight`, `interpolate_params`.
- `GJRGarch`: `__init__`, `fit`, `_fallback_forecast`, `forecast_term_structure`.
- `HestonCOS`: `__init__`, `_heston_cf`, `_cumulants_c1_c2`, `_cumulant_c4_numerical`, `_truncation_range`, `price`, `_chi`, `_psi`, `calibrate`, `get_config`.
- `EMJumpEstimator`: `__init__`, `fit`, `time_varying_intensity`, `_default_params`.
- `MLSignalPipeline`: `__init__`, `build_features`, `train`, `_make_classifier`, `predict`, `_heuristic_signal`, `get_feature_importance`.
- `ContinuousRegimeDetector`: `__init__`, `continuous_regime_prob`, `rv_iv_regime_signal`, `fit_hmm`, `predict_regime`.
- `EnhancedLSM`: `__init__`, `_chebyshev_basis`, `price`.
- `KellyCriterion`: `optimal_fraction`, `position_size`.
- `BayesianPosteriorConfidence`: `__init__`, `compute_posterior`, `update_accuracy`, `update_calibration`, `reliability_report`.
- `CrossAssetMonitor`: `vix_spillover_signal`, `shrinkage_correlation`, `correlation_signal`, `futures_term_structure`, `banknifty_nifty_ratio`.
- `GEXCalculator`: `compute_gex`.
- `AdaptiveMeshPDE`: `__init__`, `_build_adaptive_grid`, `price`, `richardson_extrapolation`.
- `MacroFeatureEngine`: `release_calendar_align`, `yang_zhang_vol`, `hurst_exponent`, `order_flow_imbalance`, `calendar_effects`.
- `QuantEngine`: `__init__`, `calibrate_sabr`, `fit_garch`, `calibrate_heston`, `fit_jump_params`, `fit_hawkes_jumps`, `fit_hmm`, `enhanced_price(S, K, T, r, q, sigma, option_type, market_price, vix, returns, bid_ask_spread, volume, median_volume, capital, use_adaptive_pde, is_american, adaptive_pde_contract_targeted, allow_full_chain_adaptive_pde)`, `get_status`.
- `InformationGeometryDetector`: `__init__`, `detect`.
- `TransferEntropyRegimePredictor`: `compute_transfer_entropy`, `predict_regime_change`.
- `MarketMakerInventory`: `estimate`.
- `OptimalEntryTiming`: `compute`.
- `ButterflyArbitrageScanner`: `scan`.
- `MicrostructureAlphaEngine`: `__init__`, `quote_age_filter`, `crossed_market_filter`, `spread_signal`, `pin_risk`, `vpin_estimate`, `combined_alpha`.
- `VarianceSurfaceArbitrage`: `__init__`, `check_joint_arbitrage`, `compute_vrp`.
- `OptimalExecution`: `estimate_impact_params`, `optimal_trajectory`.
- `LevyProcessPricer`: `__init__`, `char_function`, `price`, `_U_put`, `calibrate_from_market`.
- `ContagionGraph`: `granger_test`, `build_graph`.
- `NeuralSDECalibrator`: `__init__`, `_forward`, `drift_correction`, `diffusion_correction`, `_enforce_static_no_arb`, `calibrate`, `_mc_price`, `_flatten_params`, `_unflatten_params`.
- `RegimeCopula`: `empirical_cdf`, `clayton_density`, `gumbel_C`, `fit_kendall_tau`, `analyze`, `validate_tail_stability`.

### NOVA Unified Pipeline (`unified_pipeline.py`)

- Top-level helper: `_estimate_hurst(returns, min_n)`.
- `UnifiedPricingPipeline`: `__init__(config)`, `shadow_enqueue`, `shadow_evaluate_pending`, `shadow_record`, `should_trade`, `shadow_status`, `is_live_halted`, `price(spot, strike, T, r, q, sigma, option_type, market_state, historical_returns, _is_shadow_eval)`, `observe_trade`, `calibrate_njsde`, `get_component`, `available_components`, `missing_components`, `pipeline_status`, `train_all(spot, strike, T, sigma, r, q, historical_returns, historical_surfaces, historical_option_data, option_type)`, `train_from_historical_report`, `save`, `load`.

### OMEGA 2.0 (`omega2_model.py`, `omega2_execution_engine.py`)

- `omega2_model.py` helpers: `_safe_float`, `_safe_int`, `_clip01`, `_coerce_vol`, `_norm_cdf`, `_nearest_strike`.
- `Omega2Model`: `__init__`, `_bs_price`, `_normalize_float_map`, `_estimate_hurst`, `_estimate_hawkes_cluster`, `_estimate_term_structure_slope`, `_estimate_event_signal`, `_estimate_sentiment_score`, `_estimate_local_skew_curvature`, `_estimate_atm_iv`, `_expected_surface_iv`, `_confidence_band`, `_build_execution_context`, `price_option`, `scan_chain`, `get_last_action_matrix`, `get_last_scan_results`, `get_last_chain_context`, `get_status`.
- `omega2_execution_engine.py` helpers: `_safe_float`, `_safe_int`, `_clip01`, `_norm_cdf`, `_norm_pdf`, `_coerce_vol`, `_nearest_strike`.
- `Omega2ExecutionEngine`: `__init__`, `_bs_d1`, `_bs_gamma`, `_bs_delta`, `_normalize_map`, `_infer_strike_step`, `_fallback_gex_profile`, `build_chain_context`, `_structural_break_score`, `_build_hold_decision`, `evaluate_option`, `build_action_matrix`, `get_last_action_matrix`, `get_last_chain_context`.
- `Omega2FeatureBuilder`: `_normalize_live_input`, `extract_from_parquet_row`, `extract_from_live`, `to_array`, `build_matrix_from_parquet`.
- `Omega2Inference`: `__init__`, `_load`, `is_ready`, `_check_feature_drift`, `_to_pct`, `predict`, `_neutral_advisory`, `_extract_nirv_fv`, `get_status`.
- `Omega2Trainer`: `__init__`, `prepare_dataset`, `_compute_sample_weights`, `train_and_evaluate`, `_train_lgbm`, `_train_sklearn`, `_compute_metrics`, `save`, `load`.
- `Omega2ShadowEval`: `__init__`, `record`, `record_outcome`, `summary`, `_load_all`.

### Frontier Module APIs

- `RBergomiPricer`: `__init__`, `_fbm_covariance`, `_simulate_fbm_increments`, `_simulate_paths`, `price`.
- `TieredPricerRouter`: `__init__`, `route_price`.
- `HestonCOSPricer`: `__init__`, `_price_single`, `price`, `price_chain`, `calibrate`, `greeks`, `implied_vol`.
- `EnsemblePricer`: `__init__`, `register_model`, `price`, `update`, `get_model_rankings`, `get_recent_performance`, `_call_model`.
- `ArbFreeSurfaceState`: `__init__`, `add_slice`, `fit`, `_w_interp`, `_update_diagnostics`, `get_iv`, `_repair_butterfly`, `count_arbitrage_violations`.
- `ESSVISurface`: `__init__`, `fit`, `_estimate_theta`, `_estimate_rho`, `_estimate_phi`, `_slice_total_variance`, `_compute_liquidity_weights`, `_extract_interval_bounds`, `_refine_slice_params`, `_interp_param`, `total_variance`, `implied_vol`, `_compute_diagnostics`.
- `ScoreBasedSurfaceCompleter`: `__init__`, `add_historical_surface`, `fit`, `_score`, `complete`, `denoise`, `_fallback_completion`, `_interpolate_to_target`.
- `RBFNetwork`: `__init__`, `forward`, `gradient_k`, `gradient_T`, `hessian_kk`.
- `PINNVolSurface`: `__init__`, `fit`, `get_iv`, `get_total_variance`, `get_surface`, `_init_params`, `_roger_lee_wing_loss`, `_martingale_loss`.
- `HawkesProcess`: `__init__`, `branching_ratio`, `stationary_mean_intensity`, `intensity`, `intensity_path`, `simulate`, `log_likelihood`.
- `HawkesJumpEstimator`: `__init__`, `fit`, `time_varying_intensity`, `clustering_active`, `regime_adjustments`, `_poisson_fallback`, `_default_params`.
- `NeuralParameterNetwork`: `__init__`, `forward`.
- `NeuralJSDE`: `__init__`, `_extract_features`, `_decode_sde_params`, `_simulate`, `price`, `_mc_loss`, `calibrate`, `get_learned_dynamics`.
- `KANLayer`: `__init__`, `forward`.
- `KANCorrector`: `__init__`, `_build_network`, `_forward`, `_loss`, `_loss_grad_spsa`, `_train`, `predict_correction`, `add_sample`, `get_feature_importance`, `get_edge_splines`, `_features_to_array`.
- `HedgingNetwork`: `__init__`, `forward`.
- `DeepHedger`: `__init__`, `bsm_delta`, `bsm_price`, `train`, `_bsm_hedging_loss`, `optimal_hedge`, `hedge_diagnostics`.
- `SurfaceShockModel`: `__init__`, `train`, `sample`, `apply_shock`.
- `PathSignatureExtractor`: `__init__`, `_lead_lag_transform`, `compute_signature`.

### Primary Entrypoint Parameter Signatures

These are the main pricing, scanning, training, and execution entrypoints with their exposed parameters.

- `OMEGAModel.price_option(self, spot, strike, T, r, q, option_type, market_price, india_vix, fii_net_flow, dii_net_flow, days_to_rbi, pcr_oi, returns_30d, inr_usd_vol=0.05, hv_30d=None, iv_rank=None, iv_percentile=None, rsi=None, macd_signal=None, bb_position=None, atr_pct=None, bid=None, ask=None, volume_oi_ratio=None, sentiment_data=None, behavioral_context=None, is_live_data=False, **kwargs)`.
- `OMEGAModel.generate_trade_plan(self, omega_out, spot, lot_size=None, capital=500000)`.
- `OMEGAModel.learn_from_outcome(self, prediction_id, actual_return, actual_price=None)`.
- `OMEGAModel.scan_chain(self, spot, strikes, T, r, q, market_prices_ce, market_prices_pe, india_vix, fii_net_flow, dii_net_flow, days_to_rbi, pcr_oi, returns_30d, **kwargs)`.
- `IndiaFeatureEngine.compute_features(self, india_vix, fii_net_flow, dii_net_flow, days_to_expiry, days_to_rbi, pcr_oi, inr_usd_vol=0.05, **kwargs)`.
- `NIRVModel.price_option(self, spot, strike, T, r, q, option_type, market_price, india_vix, fii_net_flow, dii_net_flow, days_to_rbi, pcr_oi, returns_30d, inr_usd_vol=0.05, **kwargs)`.
- `NIRVModel.scan_chain(self, spot, strikes, T, r, q, market_prices_ce, market_prices_pe, india_vix, fii_net_flow, dii_net_flow, days_to_rbi, pcr_oi, returns_30d, **kwargs)`.
- `HestonCOS.price(self, S, K, T, r, q, V0, kappa, theta, sigma_v, rho, option_type='CE')`.
- `EnhancedLSM.price(self, S, K, T, r, q, sigma, option_type='PE', n_exercise_dates=None)`.
- `AdaptiveMeshPDE.price(self, S, K, T, r, q, sigma, option_type='PE', is_american=False, contract_targeted=True, allow_full_chain=False)`.
- `QuantEngine.enhanced_price(self, S, K, T, r, q, sigma, option_type='CE', market_price=None, vix=None, returns=None, bid_ask_spread=None, volume=None, median_volume=None, capital=None, use_adaptive_pde=False, is_american=False, adaptive_pde_contract_targeted=True, allow_full_chain_adaptive_pde=False)`.
- `LevyProcessPricer.price(self, S, K, T, r, q, sigma, theta, nu, option_type='CE')`.
- `UnifiedPricingPipeline.price(self, spot, strike, T, r=0.065, q=0.012, sigma=0.15, option_type='CE', market_state=None, historical_returns=None, _is_shadow_eval=False)`.
- `UnifiedPricingPipeline.calibrate_njsde(self, spot, strikes, expiries, market_prices, r=0.065, q=0.012, sigma=0.15, option_types=None, features=None, max_iter=50)`.
- `UnifiedPricingPipeline.train_all(self, spot, strike, T, sigma, r=0.065, q=0.012, historical_returns=None, historical_surfaces=None, historical_option_data=None, option_type='CE')`.
- `UnifiedPricingPipeline.train_from_historical_report(self, report, r=0.065, q=0.012, max_option_snapshots=50)`.
- `Omega2Model.price_option(self, *, spot, strike, T, option_type, market_price, r=0.065, q=0.012, india_vix=None, bid=None, ask=None, volume_oi_ratio=None, call_oi_map=None, put_oi_map=None, call_iv_map=None, put_iv_map=None, call_volume_map=None, put_volume_map=None, bid_quotes_ce=None, ask_quotes_ce=None, bid_quotes_pe=None, ask_quotes_pe=None, zero_gamma_strike=None, total_gex=None, market_state=None, returns_30d=None, days_to_rbi=None, days_to_fed=None, event_signal=None, event_pct=None, execution_context=None, actionability_penalty=1.0)`.
- `Omega2Model.scan_chain(self, *, spot, T, market_ce=None, market_pe=None, r=0.065, q=0.012, call_oi_map=None, put_oi_map=None, call_iv_map=None, put_iv_map=None, call_volume_map=None, put_volume_map=None, bid_quotes_ce=None, ask_quotes_ce=None, volume_oi_ratio_ce=None, bid_quotes_pe=None, ask_quotes_pe=None, volume_oi_ratio_pe=None, zero_gamma_strike=None, total_gex=None, market_state=None, returns_30d=None, days_to_rbi=None, days_to_fed=None, scan_strikes=None, actionability_penalty=1.0)`.
- `Omega2ExecutionEngine.build_chain_context(self, *, spot, strikes, T, r=0.065, q=0.012, call_oi_map=None, put_oi_map=None, call_iv_map=None, put_iv_map=None, call_volume_map=None, put_volume_map=None, bid_quotes_ce=None, ask_quotes_ce=None, bid_quotes_pe=None, ask_quotes_pe=None, days_to_expiry=None, market_state=None, zero_gamma_strike=None, total_gex=None)`.
- `Omega2ExecutionEngine.evaluate_option(self, *, spot, strike, option_type, fair_value, market_price, confidence_interval=None, confidence_level=50.0, profit_probability=50.0, ml_confidence=0.0, sentiment_score=0.0, surface_iv_used=None, chain_atm_iv_used=None, local_skew_curvature=None, term_structure_slope=None, hurst=None, hawkes_cluster=None, bid=None, ask=None, volume_oi_ratio=None, days_to_rbi=None, days_to_fed=None, regime=None, execution_context=None, event_signal=None, event_pct=None, actionability_penalty=1.0, observed_iv=None, expected_iv=None)`.
- `Omega2ExecutionEngine.build_action_matrix(self, results, execution_context=None)`.

### Supporting Quant and Production API Inventory

- `model_free_variance.py`: `_calendar_minutes_to_expiry`, `_to_df`, `_normalize_option_type`, `_extract_mid_quotes`, `_fill_missing_inside_range`, `_build_mid_grid`, `estimate_forward_from_chain`, `_compute_strip`, `_delta_k`, `_tail_correction`, `compute_variance_for_expiry`, `_compute_30d_variance`, `compute_vix_30d`, `compute_vix_30d_with_details`.
- `iv_solver.py`: `_Phi`, `_phi`, `_Phi_inv`, `normalised_black_call`, `_black_and_derivatives`, `_householder4`, `_initial_guess`, `implied_total_vol`, `bs_implied_vol`, `implied_volatility`.
- `vrp_state.py`: `ModelFreeVRPState.__init__`, `_safe_var`, `expected_realized_var`, `_bootstrap_realized_var`, `compute_state`, `parameter_adjustments`.
- `vrr_state.py`: `VRRStateFilter.__init__`, `get_state`, `get_adjustments`.
- `behavioral_state_engine.py`: `BehavioralInputs` dataclass; `BehavioralStateEngine._clip`, `compute_sentiment`, `compute_lottery_demand`, `compute_limits_to_arb`, `compute_dealer_flow`, `build_market_state`.
- `behavioral_agents.py`: `BehavioralAgents.__init__`, `retail_lottery_wing_inflation`, `institutional_hedging_skew`, `apply_behavioral_distortions`.
- `structural_frictions.py`: `StructuralFrictions.__init__`, `apply_stt_exercise_distortion`, `calculate_seller_margin_premium`, `overnight_gap_risk_adjustment`.
- `martingale_optimal_transport.py`: `MartingaleOptimalTransport.__init__`, `calculate_bounds`.
- `surface_checks.py`: `_as_array`, `check_butterfly_arbitrage_slice`, `check_calendar_arbitrage`, `check_monotonicity_and_convexity_of_call_prices`.
- `india_vix_synth.py`: `_ensure_bid_ask_df`, `_estimate_forward_from_chain`, `compute_synthetic_vix`, `_calculate_variance`.
- `market_conventions.py`: `is_index_option`, `get_trading_minutes`, `time_to_expiry`, `EuropeanOptionRouter.is_european`.
- `nse_specs.py`: `_to_date`, `_to_datetime`, `_normalize_symbol`, `_is_trading_day`, `_previous_trading_day`, `_next_weekday`, `_last_weekday_of_month`, `ContractSpecResolver.__init__`, `_candidate_master_files`, `_find_col`, `_normalize_contract_df`, `load_contracts`, `get_expiry_dates`, `get_lot_size`, `get_tick_size`, `time_to_expiry_minutes`, `get_default_resolver`, module-level `get_expiry_dates`, module-level `get_lot_size`, module-level `time_to_expiry_minutes`.
- `cross_exchange_validator.py`: `CrossExchangeValidator.__init__`, `update_bse_chain`, `_find_equivalent_sensex_strike`, `validate_signal`, `iv_surface_coherence`, `get_status`.
- `omega2_ml_features.py`: `_get_field`, `extract_omega_correction_units`, `Omega2FeatureBuilder._normalize_live_input`, `extract_from_parquet_row`, `extract_from_live`, `to_array`, `build_matrix_from_parquet`.
- `omega2_ml_inference.py`: `Omega2Inference.__init__`, `_load`, `is_ready`, `_check_feature_drift`, `_to_pct`, `predict`, `_neutral_advisory`, `_extract_nirv_fv`, `get_status`.
- `omega2_ml_trainer.py`: `Omega2Trainer.__init__`, `prepare_dataset`, `_compute_sample_weights`, `train_and_evaluate`, `_train_lgbm`, `_train_sklearn`, `_compute_metrics`, `save`, `load`.
- `omega2_ml_shadow_eval.py`: `Omega2ShadowEval.__init__`, `record`, `record_outcome`, `summary`, `_load_all`, `_safe_serialize`, `_safe_val`.
- `omega2_types.py`: `Omega2Decision.to_dict`, `Omega2ScanResult.to_dict`, `Omega2ActionMatrixRow.to_dict`, `Omega2TabState.from_session`.

## Application Service Function Inventory

The main application file exposes many top-level helpers. The most important groups are:

- NOVA and model caching: `_nova_observe_and_autosave`, `_get_cached_nirv_model`, `_get_cached_omega_model`, `_get_cached_omega2_model`, `_omega_artifact_mtime`.
- Cached data fetches: `_cached_option_chain`, `_cached_technical_analysis`, `_cached_india_vix`, `_cached_master_data`, `_cached_historical_learning_report_view`.
- OMEGA health UI: `_load_latest_omega_training_report_view`, `_format_historical_training_skip`, `_historical_learning_completion_status`, `_format_underlying_spot_fetch_summary`, `_format_omega_report_timestamp`, `_omega_runtime_state_text`, `_omega_artifact_state_text`, `_omega_fetch_age_seconds`, `_compute_omega_health`, `_render_omega_health_badge`, `_render_omega_diagnostics`, `_render_omega_progress_bars`, `_render_omega_accuracy_timeline`, `_render_omega_status_panel`, `_render_omega_learning_summary`.
- Runtime safety: `_mark_synthetic_fallback`, `_reset_synthetic_fallback_flags`, `_blocked_by_safety_controls`, `_is_baseline_only_mode`, `_enforce_executable_signal`, `_apply_v6_feature_flags_from_sidebar`.
- Live chain utilities: `_resolve_nse_option_chain_target`, `_fetch_live_chain_data`, `_style_live_chain`, `_prime_live_chain_control_widgets`, `_sync_live_chain_control_state_from_widgets`, `_render_live_chain_snapshot`, `_normalize_cepe`, `_normalize_scan_profile`, `_resolve_scan_profile`, `_default_moneyness_bounds`, `_resolve_moneyness_bounds`, `_scan_guardrails_for_profile`, `_moneyness_aware_thresholds`, `_derive_scan_strikes`, `_quick_liquidity_score`, `_option_moneyness_bucket`, `_normalize_expiry_ymd`, `_resolve_target_expiry`, `_get_chain_rows`, `_extract_chain_spot`, `_extract_chain_strikes`, `_validate_chain_matches_expiry`, `_store_chain_snapshot`, `_get_chain_snapshot_for_scan`, `_extract_market_price_maps`, `_extract_chain_contract`, `_dte_from_expiry`, `_collect_live_input_snapshot`.
- Paper portfolio helpers: `_get_or_create_paper_portfolio`, `_live_quote_for_contract`, `_snapshot_quote_for_contract`, `_resolve_contract_quote_snapshot`, `_portfolio_quote_getter`.
- Input synchronization: `_sync_model_inputs_from_live`, `_queue_live_input_sync`, `_apply_pending_live_input_sync`.
- Pricing helper functions: `american_option_lsm_hilpisch`, `tvr_american_option_price`, `nifty_option_price`, `stock_option_price`, `fetch_stock_data_with_retry`.
- AI Council helpers: `build_ai_context`, `_council_db_path`, `_build_council_provider_map`, `_build_council_context`, `_get_council_memory_store`, `_get_council_alert_publisher`, `_council_publish_alert_if_new`, `_ensure_council_worker`, `_sync_council_worker`, `_run_council_once_now`.
- Market status helpers: `get_ist_now`, `_format_ist_timestamp`, `_local_market_status`, `_get_upstox_meta_client`, `_normalize_market_open_flag`, `_iter_dict_nodes`, `_status_tuple_from_upstox_payload`, `_market_status_from_upstox_api`, `get_market_holidays_api`, `get_market_timings_api`, `is_market_open`, `get_market_status`.
- Alert/sidebar/session helpers: `initialize_session_state`, `_build_custom_alert_snapshot`, `_run_custom_alert_checks`, `_render_validation_sidebar`, `_render_sidebar_section_toggle`, `_render_historical_learning_sidebar`, `_sync_angel_session_state`, `_try_auto_reconnect`, `render_angel_one_sidebar`.

Major application classes include `MarketState`, `PricingReconciler`, `WalkForwardBacktester`, `AdvancedPricingEngine`, `IntelligentModelHub`, `PredictiveModelingEngine`, `ExecutiveDashboard`, `PortfolioRiskManager`, `BacktestingEngine`, `MLPricePredictor`, `DataExporter`, `SessionManager`, `RealTimeAlertEngine`, `HilpischAmericanOptionPricer`, `TVRAmericanOptionPricer`, Angel One API classes, `_SharedSmartSession`, `FastNewsFetcher`, `EventFetcher`, `AIRecommendationEngine`, `MultiStockScanner`, `GeminiTradingAssistant`, `PerplexityTradingAssistant`, `CombinedAIManager`, `CapitalBasedOptionFinder`, `DualSourceDataAggregator`, `AdvancedPatternRecognition`, `EnhancedPredictionModel`, and `OptionPricingEngine`.

## Data Provider API Inventory

- `DataProviderBase`: abstract methods `get_expiries`, `get_expired_option_contracts`, `get_expired_historical_candle_data`, `fetch_historical_candles`, `is_available`.
- `UpstoxProvider`: wraps existing Upstox engine and exposes provider protocol.
- `NseIndiaApiProvider`: normalizes NSE India package data, expiries, contracts, historical candles, OHLC.
- `NSEBhavCopyProvider`: loads cached/daily BhavCopy, filters Nifty options, discovers expiries, contracts, candles, futures spot proxy, daily snapshots.
- `DhanProvider`: optional Dhan API wrapper.
- `CSVFileProvider`: offline CSV/BhavCopy file provider.
- `MultiSourceDataProvider`: tries providers by priority, logs source attempts, merges contract sources, fetches candles by source, emits diagnostics.
- `UpstoxAPIClients`: methods for option contracts, expired historical candles, v3 historical candles, chunked best-effort fetches, v3/v2 fallback, market quote, OHLC, option Greeks, holidays, timings, market status, feed authorization, websocket URL, LTP, option chain, expiries, expired contracts.

## Paper Trading and Safeguards

The repository has two paper-trading layers:

1. `paper_portfolio.py` and `paper_trade_ui.py` power the Streamlit paper-trade user workflow.
2. `prod/paper_trader.py` and `prod/safeguards.py` provide a more formal production-style paper log and gates.

Core concepts:

- `OrderTicketDraft`: contract, intent, lots, entry price, fair value, source model, signal, quote source, spot, expected edge, prediction ID.
- `PaperPortfolio`: cash balance, open positions, closed trades, order history, workspace state, JSON persistence.
- Basket analysis: same-expiry strategy payoff, breakevens, P&L curve, risk zoom, payoff table.
- `PaperTrader`: open/closed/reconciled trades, entry/exit reconciliation, model P&L override, cancellation, gate checks, fill-gap series.
- Safeguards: shadow-mode minimum paper trades, VIX kill switch, daily P&L stop, max drawdown stop, rolling Sharpe stop, status reports, CSV history loading.

## Problems Solved

### Fair Value and Mispricing

The system attempts to estimate whether an observed option price is cheap, expensive, or fair relative to mathematical and model-enhanced fair value. It moves beyond raw LTP and implied volatility by incorporating market state, regime, surfaces, Greeks, liquidity, and confidence.

### Volatility Regime Interpretation

NIRV and QuantEngine include VIX normalization, HMM/rule-based regime detection, VRP state, roughness estimates, GARCH, SABR/SVI/eSSVI surface tooling, and volatility term-structure diagnostics.

### Execution Realism

The project includes bid/ask spread checks, liquidity scoring, volume/OI ratio, transaction cost modeling, fill confidence, slippage, paper reconciliation, and promotion gates.

### Educational Workflows

The UI exposes single-option pricing, chain scanning, strategy building, payoff diagrams, Greeks, stress tests, AI explanations, backtests, and paper trading. This makes it useful as an advanced options education environment.

### Model Governance

The repository includes golden snapshots, unit tests, validation scripts, training reports, model artifacts, reliability gates, AI Council reliability memory, and production validator concepts.

## Validation and Test State

At audit time:

- Python source outside `venv`: 157 files, about 93,338 lines.
- Test files discovered: 73.
- Test functions/classes discovered by grep: 512.
- Main modules compiled successfully with `python3 -m py_compile`.
- Full `pytest` collection failed because `tests/test_multi_index_hardening.py` imports missing `app_index_utils`.
- Running `pytest --ignore=tests/test_multi_index_hardening.py` produced 494 passing tests and 19 failing tests.

Known failing areas from the run:

- Golden NIRV confidence and theta/Greeks snapshots drift from expected values.
- Custom alert manager does not fully ignore mismatched symbol/strike/type.
- OMEGA urgency/drift wiring test does not call expected dummy ML methods.
- Production validator has pandas Series truth-value errors in market tape building.
- Runtime warnings appear in some frontier numerical modules for divide-by-zero, overflow, and invalid matrix operations.

This means the repository has meaningful validation scaffolding, but it should not be represented as fully green or production-ready until these issues are fixed.

## Security and Deployment Observations

Critical security observation:

- `.gitignore` is empty.
- `config.env` contains non-placeholder credential values for broker and AI providers.
- Documentation explicitly warns that `config.env` contains real keys and should not be committed.

Deployment observations:

- `runtime.txt` declares Python 3.12.9.
- `devcontainer.json` and `.devcontainer/devcontainer.json` use a Python 3.11 devcontainer image.
- Devcontainer `postAttachCommand` runs `streamlit run opmAI_app.py --server.enableCORS false --server.enableXsrfProtection false`.
- The deployment configuration is suitable for local/devcontainer demos, not hardened public deployment.

Recommended immediate actions:

1. Rotate all exposed credentials.
2. Populate `.gitignore` with `config.env`, `venv/`, `logs/`, `trading_data/*.db`, model artifacts, caches, and generated validation outputs.
3. Move secrets to environment variables or a secret manager.
4. Restore secure Streamlit settings for any shared deployment.
5. Add CI that blocks missing modules and failing tests.

## Product Interpretation

OMEGA is strongest when positioned as a premium quantitative finance education and simulation platform. The most credible product story is not "automatic trading bot" or "guaranteed alpha engine." It is:

> A hands-on system that teaches and demonstrates how professional-style options decision workflows combine market data, fair-value pricing, volatility, liquidity, Greeks, paper execution, and validation.

The project differentiates from a simple learning website because it implements real workflows:

- Live chain selection and source-aware fetching.
- Single-option fair-value pricing.
- Chain-level scan and filtering.
- Model diagnostics.
- Strategy payoff and basket analysis.
- Paper trade staging and persistence.
- Historical learning.
- Backtesting and promotion checks.
- AI-assisted explanation and market context.

## Technical Strengths

- Very broad applied-quant implementation.
- Clear domain focus on Indian options rather than generic textbook examples.
- Multiple model layers, not one isolated algorithm.
- Practical data-source fallbacks and source diagnostics.
- Strong paper-trading and validation intent.
- Rich UI workflow coverage.
- Substantial documentation and tests.

## Technical Weaknesses

- Main application is a very large monolith.
- Security hygiene is currently poor due to secrets and empty `.gitignore`.
- Full tests do not pass.
- No formal package structure or dependency lockfile.
- No production SaaS authentication or user/account model.
- Devcontainer deployment disables CORS/XSRF protection.
- Some advanced models are experimental and should be described as such unless backed by validation.
- Local runtime data, generated artifacts, logs, and source are mixed together.

## Recommended Roadmap

### Phase 1: Repository Hygiene and Safety

- Rotate credentials.
- Fix `.gitignore`.
- Move generated artifacts out of source tree or clearly separate them.
- Add `.env.example` only, not real config.
- Fix pytest collection and failing tests.
- Add CI.

### Phase 2: Architecture Cleanup

- Split `opmAI_app.py` into page modules and service modules.
- Create package directories: `omega/models`, `omega/data`, `omega/ui`, `omega/backtest`, `omega/paper`, `omega/ai`.
- Define typed interfaces between pricing models and UI.
- Add structured configuration management.
- Add dependency locking.

### Phase 3: Demo and Productization

- Create a deterministic demo mode with synthetic-but-labeled data.
- Build one polished flow: fetch chain -> run NIRV/OMEGA -> stage paper ticket -> show payoff -> validate.
- Add screenshots and architecture diagrams.
- Add user disclaimers and risk boundaries.

### Phase 4: Research Validation

- Refresh golden snapshots or fix pricing drift.
- Add model comparison reports.
- Run execution-aligned validation windows.
- Track calibration, confidence, and P&L outcomes.
- Separate educational metrics from live-trading readiness.

## Conclusion

This repository is an ambitious quantitative finance system that combines applied derivatives modeling, data engineering, interactive dashboards, paper trading, AI-assisted analysis, and validation infrastructure. Its strongest value is as a serious research and education platform for Indian options markets.

The codebase demonstrates substantial technical range: option-pricing mathematics, volatility modeling, surface construction, live/historical data ingestion, UI workflow design, ML residual correction, paper trading, and validation. It is far beyond a superficial portfolio website.

The repository is not yet production-grade. The most important blockers are credential hygiene, failing tests, monolithic architecture, and dev-only deployment settings. Once these are addressed, OMEGA can be credibly presented as a premium quantitative finance education and simulation platform with a strong technical foundation.
