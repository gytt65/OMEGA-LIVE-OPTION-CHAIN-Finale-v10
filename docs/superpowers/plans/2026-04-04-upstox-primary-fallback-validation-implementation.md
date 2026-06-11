# Upstox-Primary Fallback Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore Angel One as a visible fallback/audit source in Pro Backtesting and Production Validator, while keeping Upstox primary and surfacing real-data coverage plus overlap validation against Angel One.

**Architecture:** Keep the existing multi-source spine centered on `MultiSourceDataProvider`, `RealDataMarketGenerator`, and `ProductionStrategyValidator`. Add the missing Angel One UI controls in `opmAI_app.py`, then extend coverage/audit reporting in `backtester.py` so the merged real-data path records Upstox-primary coverage, Angel-first gap fills, BhavCopy second-stage fills, and overlap mismatch evidence without ever overriding canonical Upstox rows.

**Tech Stack:** Python 3.9, Streamlit, pandas, existing `backtester.py`, existing `data_providers.py`, pytest

---

## Execution Context

- Preferred: execute in the current workspace at `/Users/caaniketh/Documents/Saved models/OMEGA with live option chain`.
- Repository note: this repository currently has no initial `HEAD` commit. `git add` / `git commit` commands are included below for completeness, but if commit hygiene is unsafe at execution time, skip commit steps and note the skip explicitly in working notes.

## File Structure

**Modify:**
- `opmAI_app.py`
  - Restore Angel One in the Pro Backtesting and Production Validator source selectors.
  - Update captions and source-priority text to match the approved policy.
  - Render coverage summary and detailed audit table outputs already available or newly exposed from validator/backtester outputs.
- `backtester.py`
  - Extend `RealDataMarketGenerator` coverage reporting for Upstox-primary plus Angel/BhavCopy fills.
  - Extend `ProductionStrategyValidator` output payload so per-day audit rows and coverage summary are accessible to the Streamlit UI.
- `data_providers.py`
  - Preserve or refine provider-order semantics so fallback resolution prefers Angel One before BhavCopy when Upstox coverage is missing.

**Modify existing tests:**
- `tests/test_production_validator_ui.py`
  - Add UI/source-label assertions for Angel One visibility and updated validator wording.
- `tests/test_backtester_real_data_coverage.py`
  - Add coverage-report tests for Upstox-primary with Angel/BhavCopy fallback accounting.
- `tests/test_data_providers_multisource.py`
  - Add provider-priority tests proving Angel One is attempted before BhavCopy for missing coverage.

**Optional new test file only if existing files become too crowded:**
- `tests/test_production_validator_fallback_audit.py`

## Task 1: Add failing UI tests for Angel One visibility and wording

**Files:**
- Modify: `tests/test_production_validator_ui.py`
- Modify later: `opmAI_app.py`
- Test: `tests/test_production_validator_ui.py`

- [ ] **Step 1: Add a failing test for Pro Backtesting source labels**

```python
def test_pro_backtest_real_data_sources_include_angel_one_fallback():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Upstox API (primary)" in source
    assert "Angel One SmartAPI (fallback)" in source
    assert "NSE Bhav Copy (fallback / audit rail)" in source
```

- [ ] **Step 2: Add a failing test for Production Validator source labels**

```python
def test_production_validator_sources_include_angel_one_optional_fallback():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Angel One SmartAPI (optional fallback)" in source
    assert "Upstox API (required primary)" in source
    assert "NSE Bhav Copy audit rail" in source
```

- [ ] **Step 3: Add a failing test for the updated validator caption**

```python
def test_production_validator_caption_mentions_upstox_primary_angel_validation_and_bhavcopy_audit():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Upstox is the formal primary historical engine" in source
    assert "Angel One may fill missing coverage and provide overlap validation" in source
    assert "BhavCopy remains the independent audit rail" in source
```

- [ ] **Step 4: Run the focused UI tests to verify they fail**

Run:

```bash
python3 -m pytest -q tests/test_production_validator_ui.py
```

Expected:

- FAIL because the new Angel One source labels and validator caption do not exist yet.

- [ ] **Step 5: Commit the failing tests if repo state is safe**

```bash
git add tests/test_production_validator_ui.py
git commit -m "test: cover angel one source visibility in validator ui"
```

## Task 2: Implement the UI source-policy restore in `opmAI_app.py`

**Files:**
- Modify: `opmAI_app.py`
- Test: `tests/test_production_validator_ui.py`

- [ ] **Step 1: Update Pro Backtesting source selector labels**

Edit the real-data source expander so it exposes the approved policy:

```python
_use_upstox = st.checkbox("Upstox API (primary)", ...)
_use_angel = st.checkbox(
    "Angel One SmartAPI (fallback)",
    value=bool(st.session_state.get("angel_historical_api")),
    key="bt_src_angel",
    disabled=not bool(st.session_state.get("angel_historical_api")),
    help="Uses the connected Angel One historical session as the first fallback for missing Upstox coverage.",
)
_use_bhavcopy = st.checkbox("NSE Bhav Copy (fallback / audit rail)", ...)
```

- [ ] **Step 2: Update the displayed priority-chain summary**

Use the enabled/available state to render:

```python
_active = []
if _use_upstox and st.session_state.get("upstox_access_token"):
    _active.append("Upstox")
if _use_angel and st.session_state.get("angel_historical_api"):
    _active.append("Angel One")
if _use_bhavcopy and JUGAAD_AVAILABLE:
    _active.append("NSE BhavCopy")
```

- [ ] **Step 3: Update Production Validator source selector labels and caption**

Add Angel One explicitly while keeping Upstox-primary semantics:

```python
prod_use_upstox = st.checkbox("Upstox API (required primary)", ...)
prod_use_angel = st.checkbox(
    "Angel One SmartAPI (optional fallback)",
    value=bool(st.session_state.get("angel_historical_api")),
    key="prod_val_src_angel",
    disabled=not bool(st.session_state.get("angel_historical_api")),
)
st.caption(
    "Upstox is the formal primary historical engine. "
    "Angel One may fill missing coverage and provide overlap validation. "
    "BhavCopy remains the independent audit rail."
)
```

- [ ] **Step 4: Thread Angel One availability into provider construction**

Where the UI currently builds `_providers` or passes `angel_api=rw_angel`, make the inclusion explicit and policy-driven:

```python
rw_angel = st.session_state.get("angel_historical_api", None)
rw_gen = RealDataMarketGenerator(
    upstox_engine=None,
    angel_api=rw_angel if _use_angel else None,
    data_provider=_multi_provider,
)
```

- [ ] **Step 5: Run the focused UI tests**

Run:

```bash
python3 -m pytest -q tests/test_production_validator_ui.py
```

Expected:

- PASS for the new source-visibility and caption assertions.

- [ ] **Step 6: Commit the UI restore if repo state is safe**

```bash
git add opmAI_app.py tests/test_production_validator_ui.py
git commit -m "feat: restore angel one fallback controls in backtest ui"
```

## Task 3: Add failing tests for provider priority and Upstox-primary fallback accounting

**Files:**
- Modify: `tests/test_data_providers_multisource.py`
- Modify: `tests/test_backtester_real_data_coverage.py`
- Modify later: `data_providers.py`
- Modify later: `backtester.py`

- [ ] **Step 1: Add a failing provider-priority test**

Extend `tests/test_data_providers_multisource.py` with a targeted priority proof:

```python
def test_multisource_provider_priority_prefers_angel_before_bhavcopy_for_missing_coverage():
    provider = MultiSourceDataProvider([_UpstoxMissingProvider(), _AngelFillProvider(), _BhavCopyFillProvider()])

    df = provider.get_expired_historical_candle_data(
        expired_instrument_key="NSE_FO|TOKEN|X",
        interval="day",
        to_date="2025-09-09",
        from_date="2025-09-01",
    )

    assert float(df["close"].iloc[-1]) == 123.0
    assert provider.get_source_summary().get("angel_fill_provider", 0) >= 1
```

- [ ] **Step 2: Add a failing coverage-report test for fallback attribution**

Extend `tests/test_backtester_real_data_coverage.py` with a generator/provider double that yields:

- some days from Upstox
- a missing day filled by Angel One
- a later missing day filled by BhavCopy

Test target:

```python
def test_coverage_report_tracks_upstox_primary_angel_fill_and_bhavcopy_fill():
    gen = RealDataMarketGenerator(upstox_engine=None, angel_api=_StubAngel(), data_provider=_CoverageFallbackProvider())

    _ = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-05")
    report = gen.last_coverage_report

    assert report["primary_source"] == "upstox"
    assert report["fallback_fill_counts"]["angel_one"] == 1
    assert report["fallback_fill_counts"]["nse_bhavcopy"] == 1
```

- [ ] **Step 3: Add a failing overlap-mismatch audit test**

Still in `tests/test_backtester_real_data_coverage.py`, assert the report surfaces overlap mismatches without replacing canonical source selection:

```python
def test_coverage_report_marks_overlap_mismatch_without_overriding_upstox():
    gen = RealDataMarketGenerator(upstox_engine=None, angel_api=_MismatchAngel(), data_provider=_MismatchCoverageProvider())

    _ = gen.generate("NSE_INDEX|Nifty 50", "2025-12-01", "2025-12-03")
    report = gen.last_coverage_report

    assert report["overlap_mismatch_count"] >= 1
    assert report["primary_source"] == "upstox"
```

- [ ] **Step 4: Run the focused fallback tests to verify they fail**

Run:

```bash
python3 -m pytest -q tests/test_data_providers_multisource.py tests/test_backtester_real_data_coverage.py
```

Expected:

- FAIL because the new fallback-priority and coverage-accounting fields do not exist yet.

- [ ] **Step 5: Commit the failing tests if repo state is safe**

```bash
git add tests/test_data_providers_multisource.py tests/test_backtester_real_data_coverage.py
git commit -m "test: cover upstox primary fallback policy"
```

## Task 4: Implement Angel-first fallback accounting in `data_providers.py` and `backtester.py`

**Files:**
- Modify: `data_providers.py`
- Modify: `backtester.py`
- Test: `tests/test_data_providers_multisource.py`
- Test: `tests/test_backtester_real_data_coverage.py`

- [ ] **Step 1: Make provider priority explicit in `MultiSourceDataProvider` usage**

Do not invent a new arbitration layer. Preserve provider-order semantics and ensure construction sites place providers in this order when enabled:

```python
_providers = []
if prod_use_upstox:
    _providers.append(UpstoxProvider(...))
if prod_use_angel and rw_angel:
    # Angel remains session-driven and should be exposed through existing fallback hooks.
    ...
if prod_use_bhav:
    _providers.append(NSEBhavCopyProvider(...))
```

If `MultiSourceDataProvider` needs a small helper or summary refinement, keep it additive and order-preserving.

- [ ] **Step 2: Extend `RealDataMarketGenerator.last_coverage_report`**

Add minimal new fields without changing existing ones:

```python
self.last_coverage_report.update(
    {
        "primary_source": "upstox",
        "fallback_fill_counts": {
            "angel_one": int(...),
            "nse_bhavcopy": int(...),
        },
        "unresolved_days": int(...),
        "overlap_confirmed_count": int(...),
        "overlap_mismatch_count": int(...),
    }
)
```

- [ ] **Step 3: Preserve Upstox as canonical when overlap exists**

Where overlap validation is available, store comparison outcomes but do not replace canonical values:

```python
if upstox_row is not None and angel_row is not None:
    mismatch = abs(float(upstox_row["close"]) - float(angel_row["close"])) > tolerance
    overlap_mismatch_count += int(mismatch)
    canonical_row = upstox_row
```

- [ ] **Step 4: Run the focused fallback tests**

Run:

```bash
python3 -m pytest -q tests/test_data_providers_multisource.py tests/test_backtester_real_data_coverage.py
```

Expected:

- PASS for the new provider-priority and coverage-accounting tests.

- [ ] **Step 5: Commit the fallback implementation if repo state is safe**

```bash
git add data_providers.py backtester.py tests/test_data_providers_multisource.py tests/test_backtester_real_data_coverage.py
git commit -m "feat: add upstox-primary fallback coverage accounting"
```

## Task 5: Add failing tests for Production Validator coverage summary and per-day audit output

**Files:**
- Modify: `tests/test_production_validator_ui.py`
- Modify later: `backtester.py`
- Modify later: `opmAI_app.py`

- [ ] **Step 1: Add a failing UI test for the coverage summary labels**

```python
def test_production_validator_source_audit_labels_exist():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Upstox-covered days" in source
    assert "Angel One-filled days" in source
    assert "BhavCopy-filled days" in source
    assert "Overlap mismatches" in source
```

- [ ] **Step 2: Add a failing UI test for the detailed audit table heading**

```python
def test_production_validator_detailed_source_audit_table_exists():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Detailed Source Audit" in source
    assert "fallback source used" in source.lower()
```

- [ ] **Step 3: Run the focused validator UI tests to verify they fail**

Run:

```bash
python3 -m pytest -q tests/test_production_validator_ui.py
```

Expected:

- FAIL because the new summary labels and detailed audit table heading do not exist yet.

- [ ] **Step 4: Commit the failing tests if repo state is safe**

```bash
git add tests/test_production_validator_ui.py
git commit -m "test: cover production validator source audit outputs"
```

## Task 6: Implement Production Validator coverage summary and detailed audit table

**Files:**
- Modify: `backtester.py`
- Modify: `opmAI_app.py`
- Test: `tests/test_production_validator_ui.py`

- [ ] **Step 1: Extend `ProductionStrategyValidator` output payload**

Expose summary counts and detailed per-day audit rows in the JSON-ready report:

```python
report["data_health"]["source_coverage_summary"] = {
    "upstox_days": int(...),
    "angel_days": int(...),
    "bhavcopy_days": int(...),
    "unresolved_days": int(...),
    "overlap_mismatch_count": int(...),
}
report["data_health"]["source_audit_rows"] = [
    {
        "date": "...",
        "primary_source_status": "...",
        "fallback_source_used": "...",
        "audit_match": ...,
        "reason_code": "...",
        "notes": "...",
    },
]
```

- [ ] **Step 2: Render the summary in the Streamlit validator view**

Add a compact metrics strip or summary block in `opmAI_app.py`:

```python
st.markdown("#### Source Coverage Summary")
sv1.metric("Upstox-covered days", ...)
sv2.metric("Angel One-filled days", ...)
sv3.metric("BhavCopy-filled days", ...)
sv4.metric("Overlap mismatches", ...)
```

- [ ] **Step 3: Render the detailed audit table**

Below the summary, show a dataframe when audit rows are present:

```python
st.markdown("#### Detailed Source Audit")
st.dataframe(pd.DataFrame(source_audit_rows), hide_index=True, use_container_width=True)
```

- [ ] **Step 4: Run the focused validator UI tests**

Run:

```bash
python3 -m pytest -q tests/test_production_validator_ui.py
```

Expected:

- PASS for the new coverage summary and audit-table assertions.

- [ ] **Step 5: Run the broader targeted suite**

Run:

```bash
python3 -m pytest -q \
  tests/test_production_validator_ui.py \
  tests/test_data_providers_multisource.py \
  tests/test_backtester_real_data_coverage.py
python3 -m py_compile opmAI_app.py backtester.py data_providers.py
```

Expected:

- All targeted tests PASS
- `py_compile` exits cleanly with no syntax errors

- [ ] **Step 6: Commit the validator reporting changes if repo state is safe**

```bash
git add opmAI_app.py backtester.py tests/test_production_validator_ui.py tests/test_data_providers_multisource.py tests/test_backtester_real_data_coverage.py
git commit -m "feat: add validator fallback coverage and audit reporting"
```

## Completion Checklist

- [ ] Angel One appears again in Pro Backtesting as a fallback source.
- [ ] Angel One appears in Production Validator as an optional fallback source.
- [ ] Upstox remains explicitly primary in wording and behavior.
- [ ] Missing Upstox coverage is filled from Angel One first, then BhavCopy.
- [ ] Overlap mismatches are reported without overriding Upstox.
- [ ] Production Validator shows both a coverage summary and a detailed source audit table.
- [ ] Targeted tests and syntax checks pass.
