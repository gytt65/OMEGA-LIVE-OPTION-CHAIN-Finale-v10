# OMEGA Validation-First Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a validation-first workflow that proves or disproves NIRV/OMEGA on real data without changing the core pricing math.

**Architecture:** Add a new validation layer around the existing model instead of editing the pricing formula. The new layer has four parts: a dated transaction-cost model, a real-data historical validator for `NIRV_ONLY`, a morning-to-EOD shadow validator, and promotion gates that decide whether ML, sentiment, and behavioral adjustments are allowed to influence decisions. The implementation should reuse existing provider, backtest-learning, and scan-chain code wherever possible.

**Tech Stack:** Python, pandas, existing `data_providers.py`, existing `omega_model.py`, existing `opmAI_app.py`, pytest, Streamlit

---

## File Structure

**Create:**
- `docs/validation_protocol.md`
- `eval/cost_model.py`
- `eval/real_data_validation.py`
- `eval/shadow_validation.py`
- `tests/test_eval_cost_model.py`
- `tests/test_eval_real_data_validation.py`
- `tests/test_eval_shadow_validation.py`

**Modify:**
- `backtester.py`
- `backtest_learning.py`
- `omega_model.py`
- `opmAI_app.py`
- `README.md`

**Responsibilities:**
- `docs/validation_protocol.md`: canonical rules, pass/fail thresholds, cost assumptions by date, and stop/continue decisions.
- `eval/cost_model.py`: single source of truth for dated India options friction assumptions used by validators and backtests.
- `eval/real_data_validation.py`: historical `NIRV_ONLY` validator on real option data with walk-forward metrics.
- `eval/shadow_validation.py`: live morning-snapshot and EOD-settlement persistence/reporting.
- `backtester.py`: consume the shared cost model instead of hardcoded stale values.
- `backtest_learning.py`: accept real-validation outputs as learning/evidence artifacts, but keep synthetic rows excluded by default.
- `omega_model.py`: expose safe runtime modes and stronger ML gating without changing fair-value math internals.
- `opmAI_app.py`: add minimal validation controls and reporting surfaces without broad refactoring.

## Stop Rules

Implementation must follow these hard gates:

- If `NIRV_ONLY` fails real-data validation, stop before implementing `OMEGA_MINI`, sentiment, or behavioral pricing effects.
- If `OMEGA_MINI` does not beat `NIRV_ONLY`, do not promote `OMEGA_FULL`.
- Sentiment and behavioral adjustments must remain non-price-moving overlays until they show positive incremental lift.

---

### Task 1: Write the Canonical Validation Protocol

**Files:**
- Create: `docs/validation_protocol.md`
- Modify: `README.md`
- Test: none

- [ ] **Step 1: Write the validation protocol document**

Include these sections:

```markdown
# OMEGA Validation Protocol

## Objective
Decide whether OMEGA is worth continued full-time investment.

## Modes
- NIRV_ONLY
- OMEGA_MINI
- OMEGA_FULL

## Validation Tracks
- Historical walk-forward on real data
- Live morning-to-EOD shadow validation

## Hard Gates
- Real data only for promotion
- No synthetic rows in training by default
- Dated transaction cost schedule
- Stop if NIRV_ONLY fails
```

- [ ] **Step 2: Add explicit pass/fail thresholds**

Thresholds to document:

```markdown
- Historical NIRV_ONLY net Sharpe must be positive across multiple windows
- Historical NIRV_ONLY net Sharpe < 0.5 => stop building outward
- OMEGA_MINI must improve on NIRV_ONLY in walk-forward metrics
- Shadow validation must report net P&L, hit rate, and realized Sharpe
- Sentiment/behavioral effects cannot move price until separately validated
```

- [ ] **Step 3: Add cost assumptions with exact effective dates**

Document:

```markdown
- Brokerage: Rs 20 per executed order
- NSE equity-options transaction charge: 0.03553% on premium from 2026-03-01
- STT on options premium: 0.10% from 2024-10-01 through 2026-03-31
- STT on options premium: 0.15% from 2026-04-01
```

- [ ] **Step 4: Link the new protocol from `README.md`**

Add a short section near the validation/backtesting documentation that points to `docs/validation_protocol.md`.

- [ ] **Step 5: Commit**

```bash
git add docs/validation_protocol.md README.md
git commit -m "docs: add omega validation protocol"
```

---

### Task 2: Add a Shared Dated Transaction-Cost Model

**Files:**
- Create: `eval/cost_model.py`
- Modify: `backtester.py`
- Test: `tests/test_eval_cost_model.py`

- [ ] **Step 1: Write the failing tests for dated cost rules**

```python
from eval.cost_model import option_cost_schedule_for_date, estimate_round_trip_cost

def test_option_cost_schedule_uses_pre_april_2026_stt():
    sched = option_cost_schedule_for_date("2026-03-27")
    assert sched.stt_sell_premium_rate == 0.001

def test_option_cost_schedule_uses_post_april_2026_stt():
    sched = option_cost_schedule_for_date("2026-04-02")
    assert sched.stt_sell_premium_rate == 0.0015

def test_round_trip_cost_includes_brokerage_and_exchange_fees():
    cost = estimate_round_trip_cost(
        trade_date="2026-03-27",
        entry_premium=100.0,
        exit_premium=110.0,
        quantity=75,
    )
    assert cost > 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_eval_cost_model.py -v`

Expected: import failure or missing function failure

- [ ] **Step 3: Write `eval/cost_model.py`**

Implementation outline:

```python
from dataclasses import dataclass
import pandas as pd

@dataclass(frozen=True)
class OptionCostSchedule:
    trade_date: str
    brokerage_per_order: float
    stt_sell_premium_rate: float
    exchange_txn_rate: float
    sebi_rate: float
    stamp_buy_rate: float
    gst_rate: float

def option_cost_schedule_for_date(trade_date: str) -> OptionCostSchedule:
    ...

def estimate_round_trip_cost(...):
    ...
```

- [ ] **Step 4: Switch `backtester.py` to use the shared helper**

Replace stale hardcoded transaction-rate constants with the new helper in report-generation and cost computation paths, while preserving current behavior for synthetic runs.

- [ ] **Step 5: Run the tests**

Run: `pytest tests/test_eval_cost_model.py -v`

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add eval/cost_model.py backtester.py tests/test_eval_cost_model.py
git commit -m "feat: add dated transaction cost model"
```

---

### Task 3: Build Historical `NIRV_ONLY` Real-Data Validation

**Files:**
- Create: `eval/real_data_validation.py`
- Modify: `backtest_learning.py`
- Test: `tests/test_eval_real_data_validation.py`

- [ ] **Step 1: Write failing tests for the historical validator**

```python
from eval.real_data_validation import (
    ValidationConfig,
    build_nirv_only_rows,
    summarize_validation_report,
)

def test_build_nirv_only_rows_filters_non_real_rows(sample_real_chain_df):
    rows = build_nirv_only_rows(sample_real_chain_df, config=ValidationConfig())
    assert all(r["source_mode"] == "real" for r in rows)

def test_summary_contains_core_metrics(sample_validation_rows):
    summary = summarize_validation_report(sample_validation_rows)
    assert "net_sharpe" in summary
    assert "win_rate" in summary
    assert "max_drawdown_pct" in summary
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_eval_real_data_validation.py -v`

Expected: import failure or missing function failure

- [ ] **Step 3: Implement the historical validator**

Implementation requirements:

```python
# Reuse existing providers and NIRV pricing flow.
# Do not route through OMEGA ML, sentiment, or behavioral price adjustments.
# Use real daily data from provider stack.
# Evaluate by rolling windows and expiry-aware holds.
# Emit rows + aggregate metrics.
```

Minimum API:

```python
class ValidationConfig:
    instrument_key: str = "NSE_INDEX|Nifty 50"
    mode: str = "NIRV_ONLY"
    start_date: str = "2024-01-01"
    end_date: str = "2026-03-27"
    min_quote_coverage_ratio: float = 0.80

def run_real_data_validation(config: ValidationConfig) -> dict:
    ...
```

- [ ] **Step 4: Persist validation outputs in a reusable format**

Write JSON and parquet/csv reports under:

```text
omega_data/validation/
```

Include:

```text
rows, aggregate metrics, window metrics, coverage stats, cost assumptions
```

- [ ] **Step 5: Wire `backtest_learning.py` to read these reports safely**

Allow the learning/reporting flow to ingest real validation evidence without pretending it is synthetic backtest output. Keep `allow_synthetic=False` as the default promotion path.

- [ ] **Step 6: Run the tests**

Run: `pytest tests/test_eval_real_data_validation.py tests/test_backtest_learning.py -v`

Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add eval/real_data_validation.py backtest_learning.py tests/test_eval_real_data_validation.py tests/test_backtest_learning.py
git commit -m "feat: add real-data nirv validation runner"
```

---

### Task 4: Build Morning Snapshot and EOD Settlement Shadow Validation

**Files:**
- Create: `eval/shadow_validation.py`
- Modify: `omega_model.py`
- Modify: `opmAI_app.py`
- Test: `tests/test_eval_shadow_validation.py`

- [ ] **Step 1: Write failing tests for shadow session persistence**

```python
from eval.shadow_validation import (
    save_morning_snapshot,
    settle_eod_snapshot,
)

def test_save_morning_snapshot_persists_option_rows(tmp_path):
    report = save_morning_snapshot(..., output_root=tmp_path)
    assert report["saved_rows"] > 0

def test_settle_eod_snapshot_matches_same_contracts(tmp_path):
    settle = settle_eod_snapshot(..., output_root=tmp_path)
    assert "matched_rows" in settle
    assert "net_pnl" in settle
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_eval_shadow_validation.py -v`

Expected: import failure or missing function failure

- [ ] **Step 3: Implement `eval/shadow_validation.py`**

Core functions:

```python
def save_morning_snapshot(scan_results, chain_context, *, output_root="omega_data") -> dict:
    ...

def settle_eod_snapshot(expiry, instrument_key, latest_chain_rows, *, output_root="omega_data") -> dict:
    ...

def summarize_shadow_performance(*, output_root="omega_data", lookback_days=20) -> dict:
    ...
```

Persist:

```text
omega_data/validation/shadow_morning.parquet
omega_data/validation/shadow_eod.parquet
omega_data/validation/shadow_summary.json
```

- [ ] **Step 4: Reuse existing tracker/output fields instead of changing pricing math**

Use values already returned by `OMEGAOutput`:

```text
fair_value, nirv_fair_value, market_price, mispricing_pct, signal, confidence_level,
oos_gate_required, oos_gate_passed, prediction_id
```

Do not alter the calculation in `OMEGAOutput`.

- [ ] **Step 5: Add minimal UI buttons in `opmAI_app.py`**

Add:

```text
- "Save Morning Validation Snapshot"
- "Run EOD Settlement"
- validation summary metrics panel
```

Hook them to the existing scan results in session state instead of rebuilding the chain scanner.

- [ ] **Step 6: Run the tests**

Run: `pytest tests/test_eval_shadow_validation.py -v`

Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add eval/shadow_validation.py omega_model.py opmAI_app.py tests/test_eval_shadow_validation.py
git commit -m "feat: add shadow validation workflow"
```

---

### Task 5: Add Explicit Runtime Modes and Stronger ML Gates

**Files:**
- Modify: `omega_model.py`
- Test: `tests/test_oos_reliability_gate.py`
- Test: `tests/test_historical_learning.py`

- [ ] **Step 1: Write failing tests for runtime mode behavior**

Add tests that assert:

```python
# NIRV_ONLY ignores ML, sentiment, and behavioral price adjustments
# OMEGA_MINI uses a restricted feature subset
# ML does not activate under the new minimum-sample threshold
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_oos_reliability_gate.py tests/test_historical_learning.py -v`

Expected: missing mode support or threshold mismatch

- [ ] **Step 3: Implement explicit runtime modes**

Supported modes:

```text
NIRV_ONLY
OMEGA_MINI
OMEGA_FULL
```

Behavior:

```text
NIRV_ONLY -> no ML correction, no sentiment price adjustment, no behavioral price adjustment
OMEGA_MINI -> only a handpicked 5-10 feature ML subset
OMEGA_FULL -> existing full feature set, still behind validation gates
```

- [ ] **Step 4: Raise ML cold-start threshold and gate by evidence**

Minimum changes:

```text
- Increase MIN_SAMPLES materially above 30
- Refuse live/actionable ML influence until threshold is met
- Log active model mode and training-sample count in outputs
```

- [ ] **Step 5: Keep NIRV-derived features under ablation, not blind deletion**

Implement feature-subset support so the validation runner can compare:

```text
- MINI without NIRV-derived meta-features
- MINI with NIRV-derived meta-features
```

- [ ] **Step 6: Run the tests**

Run: `pytest tests/test_oos_reliability_gate.py tests/test_historical_learning.py -v`

Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add omega_model.py tests/test_oos_reliability_gate.py tests/test_historical_learning.py
git commit -m "feat: add runtime modes and stronger ml gates"
```

---

### Task 6: Demote Sentiment and Behavioral Logic to Overlays Until Proven

**Files:**
- Modify: `omega_model.py`
- Modify: `README.md`
- Test: `tests/test_hardening_integrations.py`

- [ ] **Step 1: Write failing tests for overlay-only behavior**

Add tests that assert:

```python
# In NIRV_ONLY, sentiment_adjustment == 0 and behavioral_impact_pct == 0
# Sentiment and behavioral diagnostics remain available for logging
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_hardening_integrations.py -v`

Expected: sentiment/behavioral still affecting fair value in protected modes

- [ ] **Step 3: Implement overlay-only behavior**

Rules:

```text
- Keep sentiment_direction, sentiment_score, and behavioral_analysis in outputs
- Prevent them from changing fair value unless a future validation gate enables them
- Surface a flag/reason showing they are informational only
```

- [ ] **Step 4: Document the new rule**

Update `README.md` so the system description reflects:

```text
Sentiment and behavioral modules are observational overlays until independently validated.
```

- [ ] **Step 5: Run the tests**

Run: `pytest tests/test_hardening_integrations.py -v`

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add omega_model.py README.md tests/test_hardening_integrations.py
git commit -m "feat: demote sentiment and behavioral layers to overlays"
```

---

### Task 7: Add a Minimal Validation Surface in the UI

**Files:**
- Modify: `opmAI_app.py`
- Test: manual verification

- [ ] **Step 1: Add a validation panel instead of broad UI refactoring**

Render:

```text
- current mode (NIRV_ONLY / OMEGA_MINI / OMEGA_FULL)
- latest historical validation report
- latest shadow summary
- stop/continue verdict
```

- [ ] **Step 2: Keep UI changes isolated**

Do not refactor unrelated tabs. Add a narrow panel near the existing OMEGA scan workflow or a single dedicated validation tab.

- [ ] **Step 3: Manual verification**

Run:

```bash
venv/bin/streamlit run opmAI_app.py
```

Expected:

```text
- Morning snapshot button appears after a scan
- EOD settlement button works on saved snapshots
- Validation metrics render without breaking existing OMEGA scan flows
```

- [ ] **Step 4: Commit**

```bash
git add opmAI_app.py
git commit -m "feat: add validation reporting surface"
```

---

### Task 8: Verification and Decision Gate

**Files:**
- Modify: none
- Test: all of the above

- [ ] **Step 1: Run focused test suites**

Run:

```bash
pytest \
  tests/test_eval_cost_model.py \
  tests/test_eval_real_data_validation.py \
  tests/test_eval_shadow_validation.py \
  tests/test_backtest_learning.py \
  tests/test_oos_reliability_gate.py \
  tests/test_historical_learning.py \
  tests/test_hardening_integrations.py -v
```

Expected: PASS

- [ ] **Step 2: Run a first historical `NIRV_ONLY` validation report**

Run:

```bash
python -m eval.real_data_validation \
  --mode NIRV_ONLY \
  --instrument "NSE_INDEX|Nifty 50" \
  --start-date 2024-01-01 \
  --end-date 2026-03-27
```

Expected outputs:

```text
- saved validation report under omega_data/validation/
- net_sharpe
- win_rate
- max_drawdown_pct
- coverage summary
- stop/continue verdict
```

- [ ] **Step 3: Enforce the decision rule**

If results are:

```text
net_sharpe < 0.5 or unstable across windows -> stop at NIRV_ONLY and do not proceed outward
net_sharpe >= 0.5 and stable -> proceed to OMEGA_MINI comparison
```

- [ ] **Step 4: Commit**

```bash
git add omega_data/validation
git commit -m "chore: record first validation report"
```

---

## Execution Order

1. Task 1
2. Task 2
3. Task 3
4. Task 8 Step 2 and Step 3 immediately after Task 3
5. Only if NIRV passes: Task 4
6. Only if NIRV passes: Task 5
7. Only if OMEGA_MINI shows lift: Task 6
8. Task 7 last

## Notes for the Implementer

- Keep core NIRV/OMEGA fair-value calculation intact.
- Prefer wrappers, modes, and gates over formula edits.
- Reuse provider and scan-chain code; do not create a second unrelated data pipeline.
- Treat real validation evidence as more important than synthetic backtest elegance.
- If any implementation path requires broad `opmAI_app.py` surgery, stop and find a narrower insertion point.
