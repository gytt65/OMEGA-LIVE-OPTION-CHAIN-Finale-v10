# OMEGA / NIRV Whitepaper

## Abstract

This whitepaper describes the architecture, mathematics, runtime flow, and practical purpose of the OMEGA and NIRV models implemented in this repository. The system is designed for Indian index options, with emphasis on Nifty-style markets where volatility clustering, skew, jump risk, event sensitivity, liquidity distortion, and regime changes materially affect option valuation.

At the highest level:

- **NIRV** is the base quantitative pricing engine.
- **OMEGA** is the residual-learning and decision layer built on top of NIRV.
- **NOVA** extends the architecture into a broader frontier multi-model pipeline, but this paper focuses primarily on the OMEGA/NIRV stack.

The core design principle is:

**structure first, machine learning second, uncertainty before action**

Instead of replacing finance with a black box, the repository uses a layered system:

1. infer market state and option context
2. compute a structured fair value with a regime-aware stochastic-volatility engine
3. learn the residual error of that engine from option-chain and microstructure features
4. reject weak trades through anomaly, liquidity, drift, confidence, and reliability gates

This results in a pricing-and-decision architecture rather than a simple prediction model.

## 1. Purpose And Problem Statement

Option pricing in live markets is not a pure textbook exercise. Even when a no-arbitrage model is mathematically sound, live option quotes can deviate because of:

- changing volatility regimes
- skew and term-structure distortions
- jump risk and clustered panic
- market microstructure noise
- liquidity vacuums and stale quotes
- behavioral or event-driven flows
- model misspecification

The purpose of OMEGA/NIRV is to answer four practical questions:

1. What is a disciplined fair value for this option?
2. How different is the live market price from that fair value?
3. Is the difference likely to be genuine, tradable, and persistent?
4. How much confidence should the system assign before taking the signal seriously?

## 2. System Positioning

The repository contains three layers of increasing sophistication:

### 2.1 NIRV

NIRV stands for **Nifty Intelligent Regime-Volatility**. It is the mathematical base layer and is responsible for:

- market-state feature construction
- regime inference
- volatility surface estimation
- option valuation under stochastic volatility and jumps
- bootstrap-based confidence and profit probability
- cost-aware BUY/SELL/HOLD signal generation
- Greeks

### 2.2 OMEGA

OMEGA stands for **Options Market Efficiency & Generative Analysis**. It is the decision-intelligence overlay on top of NIRV and is responsible for:

- residual machine-learning correction
- feature engineering from option-chain, regime, and microstructure state
- conformal uncertainty around the residual correction
- anomaly detection
- sentiment and behavioral overlays
- urgency estimation
- drift detection
- high-conviction and out-of-sample reliability filters
- trade plan generation

### 2.3 NOVA

NOVA is a broader frontier integrated pipeline containing SGM surface completion, PINN no-arbitrage surfaces, Hawkes jumps, Neural J-SDE, KAN residual correction, adaptive ensembling, conformal intervals, and deep hedging. It is relevant as the next architectural layer, but the present paper focuses on OMEGA/NIRV as the core pricing-and-action stack.

## 3. Notation

We use the following notation throughout:

- $S_t$: spot price of the underlying at time $t$
- $K$: strike price
- $T$: time to expiry in years
- $r$: risk-free rate
- $q$: dividend yield
- $\sigma$: implied volatility
- $V_t$: instantaneous variance
- $\kappa$: mean reversion speed of variance
- $\theta_v$: long-run variance level
- $\sigma_v$: volatility of variance
- $\rho_{sv}$: correlation between spot and variance shocks
- $\lambda_j$: jump intensity
- $\mu_j$: mean jump size
- $\sigma_j$: jump-size volatility
- $C_{\text{mkt}}$: observed market option price
- $C_{\text{nirv}}$: fair value produced by NIRV
- $C_{\omega}$: fair value produced by OMEGA
- $R$: residual correction predicted by the OMEGA ML layer

Unless stated otherwise, prices are per option unit and probabilities are reported in percentage form at the application boundary.

## 4. End-To-End Architecture

The operational flow is:

![Figure 1. High-level OMEGA / NIRV architecture from market inputs through NIRV base valuation, OMEGA overlays, and final actionable outputs.](figures/omega_nirv_architecture.png)

The conceptual decomposition is:

$$
C_{\omega} \approx C_{\text{nirv}} \cdot \left(1 + w_{\text{ml}} R\right) + A_{\text{sent}}
$$

where:

- $R$ is the residual correction predicted by the ML layer
- $w_{\text{ml}}$ is a bounded correction weight
- $A_{\text{sent}}$ is an optional sentiment adjustment

In the current implementation:

- $w_{\text{ml}} = 0.12$
- sentiment scaling weight is $0.05$

The architecture deliberately prevents the overlay from overwhelming the base model.

## 5. NIRV: Mathematical Core

## 5.1 India Feature Engine

NIRV begins by building India-specific features from the macro and option context. The engine computes:

### VIX z-score

$$
z_{\text{VIX}} = \text{clip}\left(\frac{\text{IndiaVIX} - \mu_{\text{VIX}}}{\sigma_{\text{VIX}}}, -4, 4\right)
$$

with default long-run values:

- $\mu_{\text{VIX}} = 14$
- $\sigma_{\text{VIX}} = 5$

### Net flow ratio

$$
\text{flow\_ratio} =
\frac{\text{FII} + \text{DII}}
{|\text{FII}| + |\text{DII}| + \varepsilon}
$$

This compresses institutional flow into a bounded directional feature in $[-1, 1]$.

### RBI event factor

$$
\text{rbi\_factor} = \exp(-0.15 \cdot \max(d_{\text{RBI}}, 1))
$$

where $d_{\text{RBI}}$ is days to next RBI event.

### Expiry gamma amplifier

$$
\text{gamma\_amp} = \frac{1}{1 + 0.5 \cdot \max(d_{\text{expiry}}, 1)}
$$

This increases as expiry approaches and acts as a proxy for expiry pin risk and gamma crowding.

### PCR deviation

$$
\text{pcr\_deviation} = \frac{\text{PCR} - \text{PCR}_{\text{eq}}}{\text{PCR}_{\text{eq}}}
$$

with equilibrium midpoint $\text{PCR}_{\text{eq}} = 1.05$.

### FX risk proxy

$$
\text{fx\_risk} = \frac{\sigma_{\text{USDINR}}}{0.08}
$$

### Composite India risk premium

$$
\text{india\_risk\_premium}
= 0.30 z_{\text{VIX}}
+ 0.20(-\text{flow\_ratio})
+ 0.15\text{rbi\_factor}
+ 0.15\text{gamma\_amp}
+ 0.10|\text{pcr\_deviation}|
+ 0.10\text{fx\_risk}
$$

This feature block supplies NIRV with a compact representation of India-specific macro and market stress.

## 5.2 Regime Detection

NIRV uses a four-state regime model:

- Bull-Low Vol
- Bear-High Vol
- Sideways
- Bull-High Vol

Each regime carries its own parameter set:

$$
(\mu, \sigma, \lambda_j, \mu_j, \sigma_j, \kappa, \theta_v, \sigma_v, \rho_{sv})
$$

### 5.2.1 Trained HMM path

When available, a Gaussian HMM is trained on:

$$
X_t =
\begin{bmatrix}
r_t \\
(\text{VIX}_t - 14)/5
\end{bmatrix}
$$

for historical return series $r_t$ and optionally normalized VIX.

The HMM produces smoothed posteriors:

$$
\gamma_t(i) = P(Z_t = i \mid X_{1:t})
$$

The final posterior over states is then mapped into the regime labels.

### 5.2.2 Manual HMM-like fallback

When the trained HMM is unavailable, NIRV uses a manual Bayesian update:

1. compute exponentially weighted Gaussian log-likelihoods for each regime
2. multiply by the transition prior
3. normalize to obtain posterior probabilities

With exponentially decayed weights:

$$
w_t \propto \exp\left(-\frac{t}{10}\right)
$$

the regime likelihood under a regime $j$ is approximated by:

$$
\log L_j
=
\sum_t w_t \log \phi(r_t; \mu_j, \sigma_j)
+ \log \phi(\text{VIX}; m_j^{\text{VIX}}, s_j^{\text{VIX}})
+ \log \phi(\text{FII}; m_j^{\text{flow}}, s_j^{\text{flow}})
+ \cdots
$$

The transition prior is:

$$
\pi_t^{-} = \pi_{t-1} P
$$

and posterior is:

$$
\pi_t \propto \pi_t^{-} \odot L_t
$$

where $P$ is the transition matrix and $\odot$ denotes elementwise multiplication.

### 5.2.3 Regime refinements

The detector also perturbs regime probabilities using:

- VIX term structure slope
- model-free variance risk premium level and slope
- zero-gamma / gamma-flip context

Hence regime inference is not only a return-series classifier but a broader market-state estimator.

## 5.3 Volatility Surface

Once regime is known, NIRV computes a regime-adaptive implied volatility surface.

The baseline parameterization is an IV-space SVI-like formula:

$$
\sigma(k)
=
\sigma_{\text{ATM}}
+ b \left[
\rho(k-m) + \sqrt{(k-m)^2 + s^2} - \sqrt{m^2 + s^2}
\right]
$$

where:

- $k = \log(K/S)$ is log-moneyness
- $\sigma_{\text{ATM}}$ is anchored to market volatility
- $b$ controls wing steepness
- $\rho$ controls skew direction
- $m$ shifts the center
- $s$ controls curvature

### 5.3.1 ATM anchor

The ATM anchor is chosen as:

- short-dated chain ATM IV if available and $DTE \le 7$
- otherwise India VIX divided by 100

followed by regime-specific additive adjustments.

### 5.3.2 Flow and expiry adjustments

NIRV modifies the surface shape using:

- flow-sensitive skew adjustment
- expiry gamma amplification
- rough-vol wing amplification when Hurst is low and maturity is short

If $H < 0.3$ and $T$ is short, wing steepness is amplified:

$$
b_{\text{rough}}
= b\left[1 + \alpha(0.5-H)T^{H-0.5}\right]
$$

with clipping for stability.

Thus the surface is not static. It responds to regime, flows, expiry pressure, and roughness.

## 5.4 Pricing Under Heston Stochastic Variance And Jumps

NIRV then prices the option using a Heston-style stochastic variance model plus jumps.

### 5.4.1 Variance process

$$
dV_t = \kappa(\theta_v - V_t)dt + \sigma_v \sqrt{V_t} dW_t^V
$$

### 5.4.2 Spot process with jumps

$$
\frac{dS_t}{S_t}
=
(r - q - \lambda_j k_j)dt
+ \sqrt{V_t} dW_t^S
+ J_t dN_t
$$

with:

$$
dW_t^S dW_t^V = \rho_{sv} dt
$$

and jump terms governed by intensity $\lambda_j$, mean $\mu_j$, and dispersion $\sigma_j$.

The implementation uses:

- Monte Carlo
- variance-reduction methods
- control variates
- quasi-random routing where enabled

The repository also cross-validates against a fast Heston COS price when available and blends if divergence is large.

## 5.5 Tiered Pricing And Optional Quant Enhancements

NIRV can optionally use a tiered pricing router:

1. surface-IV route
2. Heston COS route
3. selective Monte Carlo route

It can also incorporate:

- GARCH volatility forecasts
- EM-estimated jump parameters
- model-free variance and variance-risk-premium state
- route-quality weighting

Conceptually, the pricing layer is:

$$
C_{\text{nirv}}
=
\text{Router}\left(
S, K, T, r, q, \sigma_{\text{surface}}, \text{regime params}, \text{market state}
\right)
$$

## 5.6 Bayesian Confidence And Profit Probability

After pricing, NIRV computes:

- risk-neutral profit probability
- physical-measure profit probability
- expected PnL
- confidence score

### 5.6.1 Risk-neutral payoff and profit probability

Let terminal paths be $S_T^{(i)}$.

For calls:

$$
\Pi^{(i)} = \max(S_T^{(i)} - K, 0)
$$

For puts:

$$
\Pi^{(i)} = \max(K - S_T^{(i)}, 0)
$$

Then unit PnL is:

$$
\text{PnL}^{(i)} = \Pi^{(i)} - C_{\text{mkt}}
$$

and risk-neutral profit probability is:

$$
P_Q(\text{profit}) = \frac{1}{N}\sum_{i=1}^N \mathbf{1}\{\text{PnL}^{(i)} > 0\}
$$

### 5.6.2 Physical-measure adjustment

NIRV then shifts the distribution toward a physical measure using:

- regime drift if available
- otherwise EWMA historical drift
- otherwise zero drift

The code uses:

$$
\text{drift\_shift} = (\mu_{\text{annual}} - r + q)T
$$

and a variance-risk-premium correction:

$$
\text{VRP}_{\text{var}} = \sigma_{\text{IV}}^2 - \sigma_{\text{RV}}^2
$$

$$
\text{variance\_shift} = -0.5 \cdot \text{VRP}_{\text{var}} \cdot T
$$

so that:

$$
S_T^{(P)} = S_T^{(Q)} \exp(\text{drift\_shift} + \text{variance\_shift})
$$

This yields a tighter physical distribution when implied variance materially exceeds realized variance, which is consistent with the idea that options can be structurally expensive under positive VRP.

### 5.6.3 Bayesian bootstrap for fair-value distribution

NIRV generates a posterior-like distribution of fair values using a Bayesian bootstrap:

1. draw Dirichlet weights $w^{(b)} \sim \text{Dirichlet}(1,\dots,1)$
2. compute bootstrapped discounted fair value

$$
C^{(b)} = e^{-rT} \sum_{i=1}^N w_i^{(b)} \Pi^{(i)}
$$

3. use the empirical distribution $\{C^{(b)}\}_{b=1}^B$ to derive interval width and confidence

### 5.6.4 Confidence score

Let:

$$
CI_{5,95} = [q_{0.05}, q_{0.95}]
$$

and:

$$
\text{ci\_width}
=
\frac{q_{0.95} - q_{0.05}}{\max(C_{\text{mkt}}, \bar C, 1)}
$$

Then confidence is defined as:

$$
\text{confidence}
=
\text{clip}(100 - 500 \cdot \text{ci\_width}, 0, 99)
$$

The narrower the fair-value interval relative to option premium, the higher the confidence.

## 5.7 Signal Generation

NIRV's base signal is explicitly transaction-cost aware.

The raw mispricing percentage is:

$$
\text{misp} =
\frac{C_{\text{nirv}} - C_{\text{mkt}}}{\max(C_{\text{mkt}}, 0.01)} \times 100
$$

Per-unit transaction cost is approximated by:

$$
\text{TC}
=
\frac{\text{ask} - \text{bid}}{2}
+ \frac{\text{fees per lot}}{\text{lot size}}
$$

A trade is considered only when:

$$
|C_{\text{nirv}} - C_{\text{mkt}}| > 1.5 \cdot \text{TC}
$$

with directional thresholds requiring:

- base mispricing threshold around 3 percent
- strong physical profit probability
- adequate confidence

This makes NIRV a cost-aware decision model rather than a pure theoretical pricer.

## 5.8 Greeks

NIRV computes Greeks using a hybrid strategy:

- pathwise / likelihood-ratio Greeks for Delta, Gamma, Vega
- CRN bump-and-reprice for Theta, Rho, Vanna, Charm

This reduces the number of full reruns and keeps the Greeks layer computationally practical.

## 6. OMEGA: Residual Learning And Decision Intelligence

OMEGA takes NIRV output and asks:

**Where is the base model systematically wrong, and when should that difference matter?**

## 6.1 OMEGA Feature Space

OMEGA's feature space combines:

- moneyness and expiry geometry
- IV/HV and volatility richness
- NIRV Greeks and confidence
- institutional flow and PCR
- technical context
- HMM regime one-hot state
- microstructure variables
- cross-sectional skew and term-structure shape
- lagged mispricing persistence
- anomaly and GEX-like signals
- VRP and synthetic VIX features

This is a key design strength. The ML layer is not attempting to learn directly from price alone; it learns from a structured representation of the option and its market context.

## 6.2 Residual Target

OMEGA's ML corrector does not learn option price directly. It learns the residual:

$$
R =
\frac{C_{\text{actual}} - C_{\text{nirv}}}{C_{\text{nirv}}}
$$

This residual-learning design is central:

- it preserves the quant prior
- it reduces sample complexity
- it improves cold-start behavior
- it makes the correction interpretable as a percentage adjustment

## 6.3 ML Model And Training Loop

The ML corrector uses a tree-based gradient-boosting style regressor with:

- feature standardization
- time-series cross-validation
- adaptive retraining interval
- persistent storage
- schema validation on load

Training begins only after a minimum number of samples:

$$
N_{\min} = 30
$$

Retraining occurs adaptively every:

$$
\max(15, \lfloor N/20 \rfloor)
$$

The model output is then clipped using an adaptive cap that is tighter near ATM and looser for deep OTM options:

$$
R_{\text{clipped}} \in [-c, c]
$$

with:

$$
c = 0.10 + 0.10 \cdot \min(10|m-1|, 1)
$$

where $m = K/S$ is moneyness.

Thus OMEGA explicitly prevents its residual model from making unbounded corrections.

## 6.4 Conformal Residual Uncertainty

OMEGA can wrap the residual prediction in a conformalized interval:

$$
[R_{\text{lo}}, R_{\text{hi}}]
$$

constructed from out-of-fold residual calibration and optionally refined by regime bin.

Conceptually:

$$
R_{\text{lo}} = \hat R - q_{\alpha}
$$

$$
R_{\text{hi}} = \hat R + q_{\alpha}
$$

where $q_{\alpha}$ is a conformal quantile estimated from calibration errors, possibly adapted for:

- regime
- moneyness
- volatility state

This means OMEGA reasons in terms of **fair-value intervals**, not just fair-value points.

## 6.5 Urgency Estimation

OMEGA includes a mispricing urgency estimator based on the decay of observed residuals.

If residual magnitudes over time behave approximately like:

$$
\log |R_t| \approx a + bt
$$

then the decay rate is:

$$
\lambda = -b
$$

and half-life is:

$$
t_{1/2} = \frac{\ln 2}{\lambda}
$$

This is translated into:

- half-life in minutes
- market-take versus market-make execution hint
- urgency score

This is useful because signal validity and execution urgency are distinct problems.

## 6.6 Drift Detection

The ML layer compares the live feature vector to the training distribution:

$$
z_i = \left|\frac{x_i - \mu_i}{\sigma_i}\right|
$$

Drift is detected when:

- too many features exceed a threshold, or
- the maximum feature z-score is too large

In implementation:

- drift fraction threshold is roughly 20 percent of features above $|z|>3$
- hard max threshold is around $|z|>6$

If drift is detected, OMEGA can:

- suppress the ML correction
- revert to a pre-drift model checkpoint

This is critical in a non-stationary market.

## 6.7 EfficiencyHunter: Anomaly And Efficiency Scoring

OMEGA uses an anomaly-detection layer to decide whether a visible discrepancy is probably real.

The components include:

- Isolation Forest score
- optional Local Outlier Factor
- IV anomaly relative to VIX
- put-call parity violation
- mispricing persistence heuristic

The composite score is:

$$
\text{efficiency score}
=
\text{clip}\left(
50
+ 15 a
+ 15 v
+ 15 m
+ 5 p,
0, 100
\right)
$$

where:

- $a$ = anomaly score
- $v$ = IV-versus-VIX anomaly
- $m$ = mispricing strength
- $p$ = parity violation

This gives OMEGA a way to distinguish genuine inefficiencies from artifacts.

## 6.8 Sentiment And Behavioral Overlay

OMEGA can include:

- sentiment scores from structured LLM outputs
- headline sentiment fallback
- actor-pattern heuristics through the behavioral engine

The important design choice is that sentiment is **not** the primary valuation source. It is an overlay:

$$
A_{\text{sent}}
=
C_{\text{nirv}}
\cdot w_{\text{sent}}
\cdot s
\cdot c_s
$$

where:

- $w_{\text{sent}} = 0.05$
- $s \in [-1,1]$ is sentiment score
- $c_s \in [0,1]$ is sentiment confidence

For calls, positive sentiment raises value; for puts, the sign is inverted appropriately in the application logic.

## 6.9 OMEGA Fair Value

The OMEGA fair value is:

$$
C_{\omega}
=
C_{\text{nirv}}
\left(1 + 0.12 \cdot R\right)
+ A_{\text{sent}}
$$

and interval bounds are:

$$
C_{\omega,\text{lo}}
=
C_{\text{nirv}}
\left(1 + 0.12 \cdot R_{\text{lo}}\right)
+ A_{\text{sent}}
$$

$$
C_{\omega,\text{hi}}
=
C_{\text{nirv}}
\left(1 + 0.12 \cdot R_{\text{hi}}\right)
+ A_{\text{sent}}
$$

The use of small overlay coefficients is deliberate. The repository explicitly prevents the correction layer from overwhelming the base valuation.

## 6.10 Enhanced Signal Logic

OMEGA's directional signal is not a single threshold but a score aggregation over:

- mispricing magnitude
- physical profit probability
- model confidence
- anomaly/efficiency score
- sentiment
- ML confidence and alignment

The heuristic is a score-based voter:

- larger positive mispricing increases buy score
- larger negative mispricing increases sell score
- very high physical PoP boosts buy
- very low physical PoP boosts sell
- high confidence adds weight to the leading side
- high efficiency score boosts the side implied by mispricing
- sentiment adds directional weight
- ML confidence boosts only when the ML correction agrees with the current directional bias

This yields:

- STRONG BUY
- BUY
- HOLD
- SELL
- STRONG SELL

The logic is intentionally conservative and designed to prevent low-quality directional calls.

## 6.11 Conformal Actionability Gate

Even if OMEGA produces a directional fair-value signal, it can still force the trade to HOLD unless the observed price is sufficiently outside the predicted interval.

Let spread be:

$$
\text{spread} = \text{ask} - \text{bid}
$$

Let minimum absolute edge be:

$$
\Delta_{\min}
=
\max\left(
C_{\text{mkt}} \cdot \frac{\epsilon}{100},
0.5\cdot \text{spread}
\right)
$$

Then a quote is actionable only if:

$$
C_{\text{mkt}} < C_{\omega,\text{lo}} - \Delta_{\min}
\quad\text{or}\quad
C_{\text{mkt}} > C_{\omega,\text{hi}} + \Delta_{\min}
$$

subject also to liquidity constraints such as:

- volume/open-interest ratio
- spread ratio

This is one of the most important practical components in the system. It gives OMEGA an explicit abstention mechanism.

## 6.12 High-Conviction And OOS Reliability Gates

OMEGA can optionally apply:

- a high-conviction filter
- an out-of-sample reliability gate

The reliability gate evaluates tracked historical performance of directional signals and blocks new directional calls if:

- global accuracy is too low
- average edge is too small
- side-specific performance is weak
- regime-specific performance is weak

This means OMEGA is not only model-based but also **self-auditing**.

## 6.13 Online Learning And Outcome Tracking

OMEGA records predictions with feature vectors and later binds outcomes to them.

![Figure 3. Adaptive learning loop used by the OMEGA residual layer, from prediction and logging to realized-price observation, residual computation, and retraining.](figures/omega_nirv_learning_loop.png)

When actual realized option prices become available, it learns a pricing residual:

$$
R_{\text{realized}}
=
\frac{C_{\text{actual}} - C_{\text{base fair}}}{C_{\text{base fair}}}
$$

This updates the ML corrector over time.

The architecture therefore has a real adaptive loop:

1. make prediction
2. record context and base fair value
3. observe realized price
4. compute residual
5. retrain the correction model

## 7. Runtime Flow

The runtime flow for a single option is:

![Figure 2. Runtime inference flow for a single option, showing how the system moves from market ingestion to valuation, correction, gating, and final signal production.](figures/omega_nirv_runtime_flow.png)

1. ingest spot, strike, maturity, rates, market price, VIX, flows, PCR, returns, and optional context
2. compute India-specific market features
3. infer regime probabilities and choose active regime
4. build regime-adaptive implied volatility
5. price the option through stochastic-volatility/jump machinery or routed fast pricers
6. bootstrap fair-value uncertainty and compute physical and risk-neutral PoP
7. generate NIRV signal and Greeks
8. construct OMEGA feature vector
9. predict residual correction and uncertainty interval
10. compute anomaly/efficiency score
11. incorporate sentiment and behavioral overlays
12. form OMEGA fair value and directional score
13. apply conformal, liquidity, conviction, and OOS reliability gates
14. record prediction for future learning
15. return final OMEGA output and optional trade plan

## 8. Why This Architecture Is Strong

The strongest property of OMEGA/NIRV is that it is **physics-first and ML-second**.

That gives it several advantages over pure end-to-end learning:

- better cold-start behavior
- stronger inductive bias
- better control in sparse or illiquid regions
- easier sanity checks
- more interpretable failure modes
- more graceful abstention behavior

The ML layer is not forced to learn option pricing from scratch. It only needs to learn where the structured engine is systematically wrong.

## 9. Practical Interpretation

The system should be interpreted as:

- a fair-value engine
- a model-risk-aware corrector
- a signal-quality filter
- a decision-support system

It should **not** be interpreted as:

- a pure direction predictor
- a guarantee of alpha
- a black-box end-to-end options model

## 10. Limitations

The codebase is ambitious, but any honest whitepaper must state limitations:

### 10.1 Parameter and heuristic sensitivity

Some decision thresholds are heuristic and operationally motivated rather than fully statistically optimal.

### 10.2 Data quality dependence

The quality of the residual learner, anomaly filters, and reliability gates depends heavily on the quality of live and historical option-chain data.

### 10.3 Model-form risk

Even a regime-aware Heston-plus-jumps architecture remains an approximation to real market dynamics.

### 10.4 Sentiment and behavioral uncertainty

Sentiment and actor-pattern logic are contextual overlays, not primary valuation primitives.

### 10.5 Non-stationarity

Although drift detection and reliability gating help, structural market changes can still invalidate historical relationships.

## 11. Relationship To NOVA

NOVA extends OMEGA/NIRV into a richer frontier stack that introduces:

- SGM sparse-surface completion
- PINN no-arbitrage surfaces
- Hawkes jump clustering
- Neural J-SDE state-dependent pricing
- KAN interpretable residual correction
- ensemble weighting across models
- deep hedging
- shadow evaluation and additional actionability gates

The conceptual relationship is:

- **NIRV** = structured base valuation
- **OMEGA** = residual correction plus actionability
- **NOVA** = integrated frontier research pipeline

## 12. Conclusion

OMEGA/NIRV is best understood as a layered fair-value and actionability architecture for options.

NIRV solves the first problem:

**How should this option be valued under a regime-aware quantitative model?**

OMEGA solves the second problem:

**When, by how much, and under what conditions is the structured model likely to be wrong in the live market?**

This architecture is valuable because live option trading requires both:

- mathematical structure
- judgment about when the structure is insufficient

The repository therefore makes a strong design choice:

use quantitative finance as the anchor, machine learning as the correction, and uncertainty gating as the right to act.

That is the defining philosophy of the OMEGA/NIRV stack.

## Appendix A: Implementation Map

- `nirv_model.py`: regime detection, IV surface, pricing, bootstrap confidence, signal, Greeks
- `omega_model.py`: feature factory, residual ML correction, conformal intervals, urgency, drift, anomaly, sentiment, trade planning
- `unified_pipeline.py`: NOVA frontier extension
- `opmAI_app.py`: application and runtime orchestration
- `backtester.py`: evaluation and ablation workflow
- `historical_learning.py`: historical pull-and-train flow
- `backtest_learning.py`: retraining from accumulated pool and rollback support

## Appendix B: The One-Line Summary

OMEGA/NIRV is a structured options fair-value and decision-support system that combines regime-aware stochastic-volatility pricing, residual machine learning, anomaly detection, and uncertainty-based trade gating to decide when a market quote is meaningfully wrong and worth acting on.
