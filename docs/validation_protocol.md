# OMEGA Validation Protocol

Single source of truth for validation methodology, acceptance gates, cost assumptions, and stop rules.

---

## Validation Ladder

Validate in strict order. Do not advance to the next tier unless the current tier passes.

```
NIRV_ONLY  →  OMEGA_MINI  →  OMEGA_FULL
```

| Tier | Description | Acceptance Gate |
|------|-------------|----------------|
| `NIRV_ONLY` | NIRV mathematical base only. No ML, no sentiment, no behavioral price adjustment. | Aggregate net Sharpe >= 0.5 AND stable across windows |
| `OMEGA_MINI` | NIRV + ML correction with 8 handpicked features, strong regularization (min 200 samples) | Must beat `NIRV_ONLY` on identical dates/contracts |
| `OMEGA_FULL` | Full 55+ feature ML + sentiment + behavioral | Must beat `OMEGA_MINI` on identical dates/contracts |

---

## Historical Data Source

- **Primary:** `NSEBhavCopyProvider` (free, daily EOD, 2+ years of Nifty option chains)
- Returns: DataFrame with `[datetime, open, high, low, close, volume, oi]` per contract
- Contracts: dicts with `instrument_key`, `strike_price`, `instrument_type`, `expiry_date`

---

## Expiry Resolution

- Use provider/contract metadata first (extracted from bhav copy `EXPIRY_DT` column)
- Fallback to repo-aligned anchor rules:
  - **Pre 2025-09-01:** Thursday weekly expiry
  - **From 2025-09-01:** Tuesday weekly expiry

---

## Historical Trade Construction

### Universe
- Nifty 50 index options only
- Current target expiry (nearest weekly)
- CE and PE
- ATM and +/-1 strike only

### Entry Filter
- `abs(mispricing_pct) >= 3%`
- Non-null close price
- `volume > 0`
- `OI > 0`
- **No confidence filter** in the first `NIRV_ONLY` headline run (confidence is diagnostic only)

### Position Sizing
- 1 lot per contract
- Equal-weight across all qualifying trades

### Horizons
- **Primary:** Next-trading-day close-to-close markout (entry day close to next day close)
- **Secondary:** Hold-to-expiry

---

## Transaction Cost Model

All costs are computed by `eval/cost_model.py`. One source of truth for all validators and backtests.

### Dated Defaults

| Component | Rate | Effective Date |
|-----------|------|----------------|
| Brokerage | Rs 20 per executed order | All dates |
| NSE equity-options transaction charge | 0.03553% on premium | From 2026-03-01 |
| STT (sell side) | 0.10% on premium | Through 2026-03-31 |
| STT (sell side) | 0.15% on premium | From 2026-04-01 |
| GST | 18% on (brokerage + exchange charges) | All dates |
| Stamp duty (buy side) | 0.003% on premium | All dates |

### Slippage (Historical Validation)

Per-side slippage on premium (not inferred from bhav copy bid/ask, which is unavailable):

| Moneyness | Threshold | Slippage |
|-----------|-----------|----------|
| ATM | `abs(K/S - 1) < 0.02` | 0.4% |
| Near OTM | `abs(K/S - 1) < 0.05` | 0.8% |
| Far OTM / Deep OTM | everything else | 1.5% |

---

## Coverage Policy

- Require at least **80%** valid rows for each validation window
- Exclude low-coverage windows from aggregate metrics
- Log excluded windows explicitly
- `--dry-run` mode reports coverage and row counts without producing validation artifacts

---

## Acceptance Gates

### NIRV_ONLY Historical Gate

**PASS** if all of:
1. Aggregate net Sharpe >= 0.5
2. Performance is stable across windows

**FAIL** if any of:
- Aggregate net Sharpe < 0.5 → verdict: `FAIL_LOW_SHARPE`
- Performance is unstable → verdict: `FAIL_UNSTABLE`
- Coverage < 80% across majority of windows → verdict: `FAIL_LOW_COVERAGE`

### Definition of "Unstable"

Performance is unstable if either:
- Sharpe differs by more than 1.0 between any two consecutive 3-month windows, OR
- Any consecutive 3-month window has Sharpe < 0 while aggregate Sharpe is positive

### Machine-Readable Verdicts

The validator emits exactly one of:
- `PASS`
- `FAIL_LOW_SHARPE`
- `FAIL_UNSTABLE`
- `FAIL_LOW_COVERAGE`

### Promotion Rules

- `NIRV_ONLY` must PASS before `OMEGA_MINI` is implemented
- `OMEGA_MINI` must beat `NIRV_ONLY` on identical inputs before ML is promoted
- `OMEGA_FULL` must beat `OMEGA_MINI` before full ML is promoted
- Sentiment and behavioral logic may not move price until they show positive incremental lift in separate validation

---

## OMEGA_MINI Feature Set

Exactly these 8 features, no more:

1. `moneyness`
2. `time_to_expiry`
3. `vix_zscore`
4. `iv_hv_spread`
5. `pcr_deviation`
6. `gamma_amp`
7. `net_flow_dir`
8. `iv_rank`

**Explicitly excluded** from OMEGA_MINI (allowed only in named ablation runs):
- `nirv_fv_ratio`
- `nirv_mispricing`
- `nirv_confidence`

### ML Sample Gates

| Mode | Minimum Samples |
|------|----------------|
| `OMEGA_MINI` | 200 |
| `OMEGA_FULL` | 500 |

---

## Shadow (Live Forward) Validation

Only built if `NIRV_ONLY` passes the historical gate.

- **Morning snapshot window:** 09:30-09:45 IST
- **EOD settlement window:** 15:20-15:29 IST
- Score both raw model rows and executable-subset (after liquidity/spread filters)
- **Automatic rollback:** if rolling 30-trade Sharpe stays below 0 for 10 consecutive trading days, revert to `NIRV_ONLY`

---

## Confidence Diagnostics

The first `NIRV_ONLY` run does **not** filter on confidence. However, the report includes confidence-bucket diagnostics:
- Bucket trades by confidence quartile
- Report Sharpe, win rate, and average P&L per bucket
- This determines whether confidence would have been a useful filter (without biasing the headline result)

---

## Validation Outputs

All persisted under `omega_data/validation/`:

- `trades_NIRV_ONLY_{start}_{end}.csv` — per-trade rows
- `windows_NIRV_ONLY_{start}_{end}.csv` — per-window summaries
- `summary_NIRV_ONLY_{start}_{end}.json` — aggregate metrics + verdict
- `dryrun_{start}_{end}.json` — dry-run coverage report
- `cost_assumptions_{date}.json` — dated cost snapshot used

---

## CLI Usage

```bash
# Dry run — check data coverage
python -m eval.real_data_validation --mode NIRV_ONLY --start-date 2024-01-01 --end-date 2026-01-01 --dry-run --source bhavcopy

# Full historical validation
python -m eval.real_data_validation --mode NIRV_ONLY --start-date 2024-01-01 --end-date 2026-01-01 --source bhavcopy

# With instrument override
python -m eval.real_data_validation --mode NIRV_ONLY --instrument NIFTY --start-date 2024-01-01 --end-date 2026-01-01 --source bhavcopy
```

> **Note:** `--source multi` has been removed from the historical validator until a live secondary
> data feed (e.g. NSEIndia API or Upstox) is wired in. The app-level `MultiSourceDataProvider`
> (used in `opmAI_app.py`) is unaffected.
