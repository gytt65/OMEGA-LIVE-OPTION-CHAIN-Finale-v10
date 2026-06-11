# Upstox-Primary Fallback Validation Design

Date: 2026-04-04
Status: Approved design, pending user review of written spec
Primary files:
- `opmAI_app.py`
- `backtester.py`
- `data_providers.py`
- `tests/test_production_validator_ui.py`

## Summary

Restore and formalize a real-data source policy for the Pro Backtesting Engine and the Production Validator where:

- Upstox remains the canonical primary source
- Angel One SmartAPI is the first fallback for missing coverage
- NSE Bhav Copy is the second fallback and audit rail
- overlapping Upstox and Angel One data are compared for validation
- Upstox remains authoritative even when overlap mismatches are found
- coverage provenance is visible in both summary and detailed audit output

The target behavior applies to arbitrary user-selected date ranges. A three-month range is only an example, not a special case.

## Why This Change

The current UI wording and source controls no longer expose Angel One as a visible option in the two places where users expect to reason about real historical coverage:

- Pro Backtesting Engine data-source selection
- Production Validator data-source selection

The underlying code already contains Angel One historical support and existing fallback hooks, but the user-facing controls do not reflect the intended primary-plus-fallback model.

This creates three problems:

1. users cannot tell that Angel One is available as a real-data fallback
2. the validator messaging overstates an Upstox-and-BhavCopy-only world
3. real data quality checks across Upstox and Angel One are not surfaced clearly enough to distinguish missing data from fabricated data

## Goals

1. Keep Upstox as the primary historical source.
2. Fill missing Upstox dates from Angel One first, then BhavCopy.
3. Preserve source provenance for every filled segment or row.
4. Compare overlapping Upstox and Angel One data and report mismatches without overriding Upstox.
5. Show both a compact coverage summary and a detailed per-day audit table in Production Validator.
6. Restore Angel One visibility in the two relevant UI sections.

## Non-Goals

1. Do not promote Angel One to formal primary status in Production Validator.
2. Do not build a new peer-arbitration engine across all sources.
3. Do not silently replace Upstox data when Angel One differs.
4. Do not fabricate values for unresolved dates.
5. Do not redesign unrelated backtesting or validator panels.

## Current Relevant Structure

### Pro Backtesting UI

In `opmAI_app.py`, the real-data Pro Backtesting section renders a data-source expander labelled:

- `Data Sources (priority order — first success wins)`

It currently exposes:

- Upstox API
- NseIndiaApi
- Dhan API
- NSE Bhav Copy
- CSV import

The generator path already passes `angel_api=rw_angel` into `RealDataMarketGenerator`, using:

- `st.session_state['angel_historical_api']`

This means Angel One is present in execution plumbing but absent from the user-facing source model.

### Production Validator UI

The Production Validator expander currently renders:

- `Data Sources (Upstox primary, BhavCopy audit rail)`

It exposes:

- Upstox API
- NseIndiaApi
- Dhan API
- NSE Bhav Copy audit rail
- CSV import

Its caption states that the formal verdict assumes Upstox as primary and BhavCopy as the independent audit rail.

That formal stance is acceptable and should remain, but the UI should still acknowledge Angel One as an optional fallback and comparison source.

## Approved Source Policy

## 1. Canonical data order

For any selected date range:

1. Upstox is fetched first and treated as canonical.
2. Missing dates or missing coverage windows are identified explicitly.
3. Angel One is used first to fill those missing dates.
4. BhavCopy is used second for dates Angel One still cannot fill.
5. Any remaining unresolved dates stay unresolved and are reported as such.

This policy is deterministic and easy to reason about.

## 2. Overlap validation

When both Upstox and Angel One contain data for the same date or coverage segment:

- Upstox remains the value used for backtesting and validation math
- Angel One is used as a confirmation and mismatch signal
- any disagreement is recorded in the audit output
- disagreement never silently changes the canonical row

This gives the user real-data cross-checking without changing the formal primary-source contract.

## 3. Provenance model

Merged real-data output should carry source metadata sufficient to explain:

- primary source used
- whether fallback was required
- which fallback source filled the gap
- whether overlap confirmation was available
- whether overlap mismatch was detected
- why the row or date was included, replaced, or left unresolved

Suggested reason-code vocabulary:

- `upstox_primary`
- `upstox_missing`
- `angel_fill`
- `bhavcopy_fill`
- `overlap_confirmed`
- `overlap_mismatch`
- `unresolved_missing`

## Pro Backtesting Design

## 1. Data-source UI

In the Pro Backtesting data-source expander, add Angel One back as a visible option:

- `Upstox API (primary)`
- `Angel One SmartAPI (fallback)`
- `NseIndiaApi (optional)`
- `Dhan API (optional)`
- `NSE Bhav Copy (fallback / audit rail)`
- `CSV / Kaggle Import`

The caption should explain the priority chain based on enabled and available sources, with the preferred real-data chain:

- `Upstox → Angel One → NSE BhavCopy`

If Angel One is not connected, the UI should say so directly rather than omitting it.

## 2. Runtime behavior

When real-data mode is selected:

- request the selected date range from Upstox first
- compute missing dates or missing windows
- attempt Angel One fill for those gaps only
- attempt BhavCopy fill for remaining gaps only
- build a merged dataset plus a coverage report

The backtest should proceed with the merged real dataset if enough usable data exists. It must not invent synthetic values for unresolved real-data gaps inside this path.

## 3. Reporting

The Pro Backtesting result area should show:

- source usage summary
- fallback fill counts
- unresolved date count
- cross-source retry counts if available
- optional detailed coverage table if already supported by the generator/report layer

## Production Validator Design

## 1. Data-source UI

Keep the formal Upstox-primary wording, but expose Angel One clearly:

- `Upstox API (required primary)`
- `Angel One SmartAPI (optional fallback)`
- `NseIndiaApi (optional)`
- `Dhan API (optional)`
- `NSE Bhav Copy audit rail`
- `CSV / Kaggle Import`

The caption should be updated to reflect:

- Upstox is the formal primary historical engine
- Angel One may fill missing coverage and provide overlap validation
- BhavCopy remains the independent audit rail

## 2. Coverage summary

The validator should provide a compact summary including:

- requested range
- Upstox-covered days
- Angel One-filled days
- BhavCopy-filled days
- unresolved days
- overlap-confirmed days
- overlap-mismatch count

## 3. Detailed per-day audit table

Add or extend a per-day audit table with columns for:

- date
- instrument/context
- primary source status
- fallback source used
- Upstox value available
- Angel One value available
- mismatch flag
- reason code
- notes

This table is the user-facing proof that the validator used real-source provenance and not imaginary fill logic.

## Data Rules

1. Only provider-returned real rows may enter the merged real-data dataset.
2. Fallback rows must carry source provenance.
3. Validation uses overlap on real rows only.
4. Missing coverage that no source can satisfy remains unresolved.
5. Upstox remains authoritative when overlap conflicts occur.

## Testing Plan

Add focused regression tests for:

1. Pro Backtesting UI shows Angel One again in the data-source list.
2. Production Validator UI shows Angel One as optional fallback.
3. Upstox-primary wording remains intact in Production Validator.
4. Missing Upstox coverage is filled from Angel One first.
5. BhavCopy is only used after Angel One cannot fill the same gap.
6. Upstox-vs-Angel overlap creates mismatch audit rows without replacing Upstox values.

## Risks

1. Existing generator code may track coverage at a coarser level than per-day rows, so some reporting refinement may be needed.
2. Angel One historical coverage may differ by instrument and interval, so gap-filling logic must stay explicit and not assume symmetry.
3. Production Validator wording must stay aligned with actual formal verdict logic so UI does not imply Angel One is now the canonical benchmark.

## Implementation Direction

Implement as an additive source-policy layer over the current generator and validator flow:

- restore Angel One in the UI
- formalize Upstox-primary plus fallback ordering
- extend reporting and audit visibility
- preserve the existing validator contract that Upstox is authoritative

This achieves the requested behavior with lower risk than a full multi-source engine rewrite.
