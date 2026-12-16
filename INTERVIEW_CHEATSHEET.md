# OMEGA / NIRV — Interview Cheat Sheet

Read Part 0 and Part 1 twice. Everything else is reference.
Every number in here was checked against the code (file names given), not guessed.

---

## PART 0 — The 60-second pitch (memorise this)

> "OMEGA is an options pricing and decision-support system I built for NSE Nifty 50 index options.
> It has two parts. **NIRV** is the mathematical core: it figures out what market regime we're in,
> builds a volatility surface, and prices the option with a Heston stochastic-volatility model plus
> jumps, giving a fair value with a confidence interval. **OMEGA** sits on top: a machine-learning
> layer that learns where NIRV is *systematically wrong* in live markets, and then a set of gates
> (anomaly, liquidity, confidence, past reliability) that decide whether a gap between model price
> and market price is a real, tradable mispricing or just noise.
> The philosophy is **maths first, ML second, uncertainty before action** — ML only corrects the
> quant model by a small bounded amount, it doesn't replace it. It's a research prototype: I've
> validated it on synthetic backtests and paper trading, not with real capital."

**The one formula to remember:**

```
OMEGA_price = NIRV_price × (1 + 0.12 × ML_residual) + sentiment_adjustment
```
- `0.12` = ML can move the price by at most ~12% of its predicted residual (and the residual itself is clipped to ±10–20%). So ML is a nudge, not the driver.
- sentiment adjustment is capped at 5% weight.

**The "why" in one line:** Black-Scholes is wrong in known ways (constant vol, no jumps). Fix the
structure with better maths (NIRV), then let ML learn only what's *left over* (OMEGA), and refuse to
trade unless the edge is bigger than the model's own uncertainty plus transaction costs.

---

## PART 1 — Quant finance basics (you said you forgot everything; start here)

### 1.1 What is an option?
- **Call (CE in India):** right to *buy* at strike K on expiry. Pays `max(S_T − K, 0)`.
- **Put (PE):** right to *sell* at K. Pays `max(K − S_T, 0)`.
- **Premium** = the price you pay today. **Fair value** = what it *should* cost.
- Nifty options are **European** (exercise only at expiry) and **cash-settled** (no delivery; you get the difference in rupees). This matters: European options have closed-form/characteristic-function solutions, and no early-exercise problem.
- **Lot size** = contracts come in lots (the repo defaults to 65). **Weekly** expiries make short-dated options very important (gamma risk).

### 1.2 What drives the price? (inputs)
| Symbol | Meaning |
|---|---|
| S | spot (current Nifty level) |
| K | strike |
| T | time to expiry **in years** (7 days = 7/365) |
| r | risk-free rate (~6.5–7% in India) |
| q | dividend yield (~1.2–1.3%) |
| σ | volatility — **the only input you can't observe** |

### 1.3 Black-Scholes in plain English
- Assumes the index follows geometric Brownian motion with **constant volatility** σ, no jumps.
- Price = discounted expected payoff **under the risk-neutral measure**.
- It's a quote convention more than a belief: traders quote options in **implied volatility (IV)**, i.e. "which σ plugged into BS gives the market price?"

### 1.4 Implied vs realised volatility
- **Implied vol (IV):** backed out of market prices. A forward-looking, risk-adjusted number.
- **Realised/historical vol (HV/RV):** what the index actually did.
- **Variance Risk Premium (VRP) = IV² − RV².** On average IV > RV (people pay for insurance), so option *sellers* collect a premium on average, but with fat left-tail risk. This repo models VRP explicitly (`vrp_state.py`, `model_free_variance.py`).

### 1.5 Why Black-Scholes fails (this is the thesis of NIRV)
1. **Volatility smile/skew:** if BS were right, IV would be the same for every strike. In reality it isn't. Equity indices have a **skew** (OTM puts have higher IV — crash protection is expensive).
2. **Volatility clusters and is stochastic:** calm periods and violent periods persist.
3. **Jumps:** gaps on budget day, RBI decisions, election results, global shocks.
4. **Volatility and price are negatively correlated** (leverage effect): when the market falls, vol spikes.
→ So you need **stochastic volatility + jumps**. That's Heston + Merton.

### 1.6 The Greeks (sensitivities)
| Greek | Measures | Intuition |
|---|---|---|
| **Delta** | ∂price/∂S | how much option moves per ₹1 in Nifty; roughly "probability ITM" |
| **Gamma** | ∂Δ/∂S | how fast delta changes; huge near expiry and ATM |
| **Vega** | ∂price/∂σ | sensitivity to volatility |
| **Theta** | ∂price/∂time | daily time decay |
| **Rho** | ∂price/∂r | rate sensitivity (small for short-dated) |
| **Vanna** | ∂Δ/∂σ | delta vs vol cross-effect |
| **Charm** | ∂Δ/∂time | delta decay over time |

### 1.7 Put-call parity (a free sanity check)
`C − P = S·e^(−qT) − K·e^(−rT)`. If market prices violate this beyond costs, something's off (stale quote, bad data). The code uses parity violation as one anomaly input.

### 1.8 Risk-neutral (Q) vs real-world (P) measure — **expect this question**
- **Q (risk-neutral):** drift = r − q. Used for *pricing* (no-arbitrage). Doesn't say what will actually happen.
- **P (physical):** the real-world distribution, with real drift and real vol.
- "Probability of profit" must be computed under **P**, not Q. NIRV computes both and reports the physical one for trading decisions. (See §2.6.)

---

## PART 2 — NIRV: the mathematical core (`nirv_model.py`, ~3,100 lines)

NIRV = **N**ifty **I**ntelligent **R**egime-**V**olatility.

### 2.1 Pipeline
```
market inputs → India features → regime (HMM) → vol surface (SVI-like) → Heston+jumps price
→ bootstrap confidence → physical profit probability → cost-aware BUY/SELL/HOLD + Greeks
```

### 2.2 India-specific feature engine (`IndiaFeatureEngine`)
Compresses local market stress into a composite **India risk premium**:
`0.30·VIX z-score + 0.20·(−flow ratio) + 0.15·RBI-event factor + 0.15·expiry-gamma amplifier + 0.10·|PCR deviation| + 0.10·FX risk`
- **India VIX** z-scored vs mean 14 / std 5.
- **FII/DII flow ratio** = (FII+DII)/(|FII|+|DII|), bounded in [−1,1]. Foreign flows move Nifty.
- **RBI factor** = exp(−0.15·days to RBI meeting): stress rises as the event approaches.
- **Expiry gamma amplifier** = 1/(1+0.5·days to expiry): pin/gamma risk grows near expiry.
- **PCR** (put-call ratio) vs equilibrium ~1.05; **USD/INR vol** as FX stress.
*Honest note:* weights are expert-set heuristics, not statistically estimated.

### 2.3 Regime detection (`RegimeDetector`) — HMM with 4 states
- **Hidden Markov Model:** the market has a hidden "state" you can't see; you infer it from returns + VIX. Learned with EM (Baum-Welch); posteriors via forward-backward.
- 4 regimes, each with its own full parameter set:

| Regime | σ (daily) | θ_v (long-run variance) | ρ (spot-vol corr) | jump intensity λ | mean jump |
|---|---|---|---|---|---|
| Bull–Low Vol | 0.8% | 0.012 | −0.40 | 0.02 | +0.5% |
| Bear–High Vol | 1.8% | 0.045 | −0.75 | 0.08 | −1.5% |
| Sideways | 1.0% | 0.020 | −0.50 | 0.03 | 0 |
| Bull–High Vol | 1.6% | 0.035 | −0.55 | 0.06 | +1.0% |

- **Three-tier fallback:** (0) trained `hmmlearn` GaussianHMM → (1) hand-coded Bayesian forward step → (2) conservative rule-based fallback. Graceful degradation if a library is missing.
- Regime probabilities are further nudged by VIX term-structure slope, VRP, and gamma-flip context.
- **Why regimes?** One parameter set can't fit calm and crash markets. Crash regimes have higher vol-of-vol, stronger negative correlation, more jumps.

### 2.4 Volatility surface (`VolatilitySurface`) — SVI-like
- **Smile** = IV as a function of strike. **Surface** = smile across expiries.
- **SVI (Stochastic Volatility Inspired)** is Gatheral's parametrisation: a hyperbola in log-moneyness `k = ln(K/S)` with parameters controlling level, skew (ρ), wing steepness (b), shift (m), curvature (s). It fits real smiles with few parameters and is easy to keep arbitrage-free.
- Here: `σ(k) = σ_ATM + b[ρ(k−m) + √((k−m)² + s²) − √(m² + s²)]` (an IV-space variant).
- ATM anchor: short-dated chain ATM IV if ≤7 DTE, else India VIX/100, then regime adjustments.
- Add-ons: flow-sensitive skew, expiry gamma amplification, and a **rough-vol** wing boost for small Hurst exponent.
- Repo also has `essvi_surface.py` (eSSVI), `arbfree_surface.py` and `surface_checks.py` (butterfly and calendar **no-arbitrage** checks).
- **No-arbitrage conditions to know:** *butterfly* (the smile can't imply negative density) and *calendar* (total variance must not decrease with maturity).

### 2.5 Pricing engine (`HestonJumpDiffusionPricer`)
**Heston (1993) stochastic variance:**
```
dS/S = (r − q − λk)dt + √V dW_S + J dN        (Merton jump part)
dV   = κ(θ − V)dt + σ_v √V dW_V ,   corr(dW_S, dW_V) = ρ
```
- κ = speed variance reverts, θ = long-run variance, σ_v = vol-of-vol, ρ < 0 produces **equity skew** (leverage effect).
- **Merton jumps:** Poisson arrivals with intensity λ, log-normal jump size. `−λk` is the **compensator** (k = E[e^J − 1]) that keeps the discounted price a martingale under Q.
- **Feller condition** `2κθ ≥ σ_v²` keeps variance strictly positive. *Interesting detail:* Bear–High Vol regime parameters violate it (2·1.5·0.045 = 0.135 < 0.45² = 0.2025), which is exactly why the code uses the **QE scheme** rather than naive Euler.
- **Monte Carlo with variance reduction (know these four):**
  1. **QE scheme (Andersen 2008)** — accurate variance simulation; avoids negative variance without truncation bias.
  2. **Antithetic variates** — simulate Z and −Z; cancels noise.
  3. **Control variate with Black-Scholes** — BS has a known price, so subtract the MC's BS error from the Heston estimate. Big error reduction.
  4. **Sobol quasi-random numbers (QMC)** — low-discrepancy sequences, error ~O(1/N) instead of O(1/√N). Default 50,000 paths.
- **Speed tiers (`pricer_router.py`):** surface-IV route → **Heston COS** (Fang-Oosterlee Fourier-cosine method, ms-fast) → selective Monte Carlo. Cross-checks MC against COS and blends if they disagree.

### 2.6 Confidence + profit probability
1. Simulate terminal prices S_T under Q.
2. Payoff − market price → P&L distribution → **risk-neutral PoP**.
3. **Shift to physical measure:** `S_T^P = S_T^Q · exp((μ − r + q)T − 0.5·(σ_IV² − σ_RV²)T)`. The second term (VRP correction) narrows the real distribution when implied vol > realised vol. This is the key Q→P bridge.
4. **Bayesian bootstrap:** draw Dirichlet(1,…,1) weights over the paths, re-compute discounted fair value many times → a distribution of fair values.
5. `confidence = clip(100 − 500 × CI_width/price, 0, 99)`. Narrow interval → high confidence.

### 2.7 Signal: cost-aware, not just "model ≠ market"
- Mispricing % = (model − market)/market.
- Trade only if `|model − market| > 1.5 × transaction cost`, where cost ≈ half-spread + fees/lot.
- Plus thresholds: ~3% minimum mispricing, strong physical PoP, adequate confidence.
- **Why:** a "mispricing" smaller than the bid-ask spread isn't capturable.

### 2.8 Greeks (`GreeksCalculator`)
Hybrid: pathwise/likelihood-ratio for Delta/Gamma/Vega; **bump-and-reprice with Common Random Numbers (CRN)** for Theta/Rho/Vanna/Charm. CRN = reuse the same random numbers when bumping, so differences aren't swamped by MC noise.

### 2.9 Other components worth name-dropping
- `iv_solver.py` — **Jaeckel "Let's Be Rational"**: machine-precision IV in 2–3 iterations, no bisection.
- `FractionalBrownianMotion` / Hurst exponent — **rough volatility** (Gatheral et al.: vol is rougher than BM, H ≈ 0.1).
- `EntropyEnsemble`, `MispricingSignal`, `BayesianConfidenceEngine`.

---

## PART 3 — OMEGA: the ML + decision layer (`omega_model.py`, ~3,800 lines)

### 3.1 The six layers
| Layer | What | Tech |
|---|---|---|
| 0 | NIRV base fair value | maths |
| 1 | **ML residual correction** | gradient boosting (XGBoost/LightGBM/sklearn) |
| 2 | **Anomaly / efficiency detection** | Isolation Forest + LOF |
| 3 | **Sentiment** | Gemini / Perplexity LLM output ∈ [−1, +1] |
| 4 | **Behavioural engine** | actor patterns (FII, RBI, Fed...) |
| 5 | **Adaptive learning** | log prediction → observe outcome → retrain |

### 3.2 Layer 1 — Why residual learning? (**the key design question**)
- The ML does **not** predict the option price. It predicts the **error of NIRV**:
  `R = (C_actual − C_nirv) / C_nirv`.
- Why this is smart:
  - **Preserves the maths prior** — the model starts from a good answer.
  - **Much smaller learning problem** — error is small and structured, price is huge and nonlinear.
  - **Cold-start safe** — no data → R = 0 → pure NIRV.
  - **Interpretable** — "ML says +3%".
- **Safety rails:** cap of `c = 0.10 + 0.10·min(10|K/S − 1|, 1)` (tighter near ATM, looser far OTM); only 12% weight; **time-series cross-validation** (no look-ahead); **drift detection** (if ~20% of features have |z|>3, or any |z|>6, suppress ML and roll back to the last checkpoint); retrain every `max(15, N/20)` samples.
- **Runtime ladder:** `NIRV_ONLY` → `OMEGA_MINI` (8 hand-picked features, needs ≥200 samples) → `OMEGA_FULL` (all layers, ≥500 samples). Earn trust step by step.
- **Features (~50+):** moneyness, time-to-expiry, VIX z-score, IV−HV spread, regime one-hot, FII/DII flow, PCR, bid-ask spread, skew/term-structure shape, lagged mispricing, GEX, VRP...

### 3.3 Conformal prediction (uncertainty around the ML)
- **Idea:** use out-of-fold residuals to build a distribution-free prediction interval `[R̂ − q, R̂ + q]` with finite-sample coverage guarantee *if data are exchangeable*.
- Gives an OMEGA fair-value **interval**, not just a point.
- **Caveat to volunteer:** time series aren't truly exchangeable, so coverage is approximate; the repo adapts by regime/moneyness bins.

### 3.4 The actionability gate (the "right to act")
A quote is tradable only if the market price lies **outside** the OMEGA interval by more than `max(ε% × price, 0.5 × spread)`, and passes liquidity checks (volume/OI, spread ratio). Otherwise → HOLD. **Abstention is a feature.**
Extra gates: **high-conviction filter** and **out-of-sample reliability gate** (blocks new calls if tracked hit-rate or average edge is poor, overall, by side, or by regime). The system audits itself.

### 3.5 Layer 2 — EfficiencyHunter
- **Isolation Forest:** anomalies are isolated in fewer random splits. Flags unusual (feature) combinations.
- Composite efficiency score 0–100 = 50 + 15·anomaly + 15·IV-vs-VIX + 15·mispricing + 5·parity violation. Separates real dislocations from data artefacts.

### 3.6 Urgency / half-life
Fits `log|R_t| ≈ a + b·t`; decay λ = −b; half-life = ln2/λ. Tells you how fast mispricings close → "hit the ask now" vs "work a limit order".

### 3.7 Layers 3–4 (be careful here, they're soft)
- Sentiment: LLM output turned into a bounded score; adjustment = `C_nirv × 0.05 × sentiment × confidence`. Deliberately small.
- Behavioural: prospect-theory kernel + disposition-flow predictor, heuristic actor patterns. **Say plainly these are overlays, not core valuation.**

### 3.8 Trade plan
`TradePlanGenerator`: entry/stop/target and **Kelly sizing**: `f* = (p·b − q)/b`, p = win prob, b = win/loss ratio, q = 1−p. Use *fractional* Kelly in practice (full Kelly is volatile and very sensitive to errors in p).

---

## PART 4 — `quant_engine.py`: 15+ supporting methods (one-liners)

| Method | One-line explanation |
|---|---|
| **SABR** (Hagan 2002) | Stochastic-vol model with a closed-form IV approximation, used to fit smiles per expiry |
| **GJR-GARCH(1,1)** | Vol forecast with the **leverage effect** (bad news raises vol more than good news) |
| **Heston COS** | Fast Fourier-cosine pricing from the characteristic function |
| **EM jump estimator** | Fits Gaussian-mixture "diffusion + jump" to returns by Expectation-Maximisation |
| **Longstaff-Schwartz (LSM)** | Monte Carlo for early-exercise via regression (Chebyshev basis) |
| **Kelly criterion** | Position sizing |
| **GEX (gamma exposure)** | Dealer net gamma by strike; negative → moves amplified (momentum), positive → dampened (mean reversion) |
| **Adaptive-mesh PDE** | Finite-difference check of prices |
| **Bayesian posterior confidence** | Updates belief in signals |
| **Lévy processes, Neural SDE, regime copula, transfer entropy, info geometry, butterfly-arbitrage scanner, optimal execution (Almgren-Chriss style), market-maker inventory** | Experimental extras |

---

## PART 5 — NOVA (the frontier layer; mention only if asked)
`unified_pipeline.py` + `sgm_surface.py`, `pinn_vol_surface.py`, `hawkes_jump.py`, `neural_jsde.py`, `kan_corrector.py`, `deep_hedging.py`, `ensemble_pricer.py`.
- **SGM:** score-based generative model to complete sparse vol surfaces.
- **PINN:** physics-informed neural net with no-arbitrage penalties.
- **Hawkes process:** self-exciting jumps — jumps cluster (a shock raises the chance of another).
- **Neural jump-SDE:** neural networks for the drift/diffusion.
- **KAN:** Kolmogorov-Arnold Network, interpretable residual corrector.
- **Deep hedging (Buehler et al.):** learn hedging policy directly under costs.
- Ensemble with adaptive weights + conformal intervals + shadow-mode evaluation.
**Be honest:** this is research-grade scaffolding; the repo's own bug list notes the deep hedger's optimiser (Nelder-Mead on 481 parameters) is inadequate and the Hurst estimate from daily data is noise.

---

## PART 6 — Likely interview questions & strong answers

**Q1. Why not just use Black-Scholes?**
Constant vol and lognormal returns contradict the observed smile/skew, vol clustering and jumps. For Nifty weeklies near expiry the errors are largest. I use it only as a benchmark and a control variate.

**Q2. Why Heston, and why add jumps?**
Heston gives a mean-reverting random variance and ρ<0 produces skew, but it can't fit the very short-dated steep smile on its own; jumps add short-maturity skew and fat tails. Combined they match both the term structure and the wings better.

**Q3. How do you calibrate Heston?**
*Honest answer:* NIRV does not do a full per-snapshot Heston calibration to the option surface. Parameters are **regime-conditional priors** (per HMM state), refined using the surface/ATM anchor, with optional EM jump estimates and a GARCH forecast. There's a Heston-COS and SABR calibrator in `quant_engine.py` for fitting to market quotes. If asked, say the next step is a proper joint calibration with a vega-weighted loss.

**Q4. What does your ML actually learn?**
The relative residual of NIRV vs. realised/observed price. Gradient boosting on ~50 features, bounded to ±10–20% and weighted 0.12. When it hasn't enough data it outputs zero.

**Q5. How do you avoid overfitting / look-ahead bias?**
Time-series (walk-forward) cross-validation, minimum-sample thresholds, bounded corrections, drift detection with rollback, an OOS reliability gate, and a shadow/paper-trading stage before anything is acted on. Plus the validation ladder NIRV_ONLY → MINI → FULL.

**Q6. How do you know it makes money?**
*Honest answer:* I don't claim that. The project's own docs rate it as a well-built research system whose **empirical validation is still outstanding**. I've done synthetic Heston+jump backtests with costs (brokerage and STT) and paper trading. Real out-of-sample P&L on live chains is the next milestone, and I'd treat any backtest edge sceptically until I have that.

**Q7. Risk-neutral vs physical probability?**
Q is for pricing; P is for forecasting outcomes. I simulate under Q, then re-weight via drift and a variance-risk-premium term to estimate real-world profit probability.

**Q8. What's the VRP and how do you use it?**
IV² − RV². Positive on average. I use it in the Q→P adjustment, as a regime feature, and as an ML input.

**Q9. How do you handle transaction costs and liquidity?**
Signal needs |edge| > 1.5× (half-spread + fees); the conformal gate requires edge outside the interval plus half the spread; volume/OI and spread-ratio filters.

**Q10. Where does it break?**
- Model risk: Heston+jumps is still an approximation.
- Non-stationarity: relationships drift; drift detector helps but doesn't solve.
- Data quality: stale quotes, missing spot. (The repo's own roadmap flags a bug where missing spot defaulted to strike in historical learning.)
- Heuristics: India-risk-premium weights, gate thresholds are not statistically optimised.
- VIX is a 30-day measure; using it as an anchor for 0–7 DTE options is crude (roadmap item: ATM vol term structure).

**Q11. What's the Greeks' use here?** Risk reporting, hedge ratios, strategy payoff/risk views, and ML features.

**Q12. Why Sobol / control variates?** Cheaper accuracy: for the same CPU budget you get smaller standard error. Matters because it runs live inside a dashboard.

**Q13. What is an HMM and why 4 states?** A Markov chain on hidden states with emission distributions; I chose four to separate trend direction × volatility level (bull/bear × low/high) plus a sideways state. The number is a modelling choice — I'd validate by BIC/out-of-sample likelihood.

**Q14. Explain SVI arbitrage.** Butterfly arbitrage ⇒ negative implied density; calendar arbitrage ⇒ total variance decreasing in T. I check both (`surface_checks.py`).

**Q15. Why conformal rather than just standard errors?** Distribution-free, model-agnostic, finite-sample coverage under exchangeability; tree ensembles don't give calibrated intervals by default.

**Q16. What would you do next?** (1) proper surface calibration with vega-weighted loss; (2) rigorous walk-forward evaluation on real NSE chains vs a BS-with-SVI baseline, with costs; (3) intraday term structure for the ATM anchor; (4) replace heuristic weights with estimated ones; (5) strip the experimental modules that haven't earned their place.

---

## PART 7 — Architecture & engineering talking points
- **Stack:** Python, NumPy/SciPy, scikit-learn/XGBoost/LightGBM, hmmlearn, arch, Streamlit, SQLite, Plotly.
- **Data:** Upstox v3 (primary live chains), NSE fallback, plus others (Angel One, Dhan, BhavCopy/CSV).
- **Dashboard** `opmAI_app.py` (~31k lines): live chain, regime view, Greeks, paper trading, strategy builder with payoff charts, historical learning, backtesting.
- **Safeguards:** kill switch, strict live-data mode, cold-start safe ML, optional-dependency fallbacks.
- **Tests:** ~500 tests; at the last audit ~19 failing and a missing module blocked full collection. Say so if asked.
- **Honest scale statement:** large repo, much experimental scaffolding. The *core* you can defend line by line is NIRV + OMEGA residual/gating.

---

## PART 8 — How to carry yourself
1. **Lead with the problem and the design principle, not the module list.**
2. **Own the limits.** A quant interviewer trusts "I haven't validated this out-of-sample yet" far more than inflated claims.
3. **Be ready to derive:** put-call parity, Greeks intuition, why control variates work, what Feller means.
4. **If you don't remember a detail, say how you'd check it** ("the parameters live in `RegimeDetector.REGIME_PARAMS`; I'd have to look up the exact κ values").
5. **Know what you built vs. integrated.** Standard methods (Heston, SVI, COS, SABR, Jaeckel, Isolation Forest) are published techniques. Your contribution is the *architecture*: regime-conditioned pricing, bounded residual learning, uncertainty-gated actionability, India-specific features, and the validation ladder. Say it that way.

---

## Glossary (quick)
ATM/ITM/OTM = at/in/out of the money · BS = Black-Scholes · CE/PE = call/put (NSE) · COS = Fourier-cosine pricing · CRN = common random numbers · DTE = days to expiry · FII/DII = foreign/domestic institutional investors · GEX = gamma exposure · HMM = hidden Markov model · IV/RV = implied/realised vol · PCR = put-call ratio · PoP = probability of profit · SVI = stochastic vol inspired · VIX = India VIX (30-day implied vol, in %) · VRP = variance risk premium.

*Educational/research software, not financial advice.*
