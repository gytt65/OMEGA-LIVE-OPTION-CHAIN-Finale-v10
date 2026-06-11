# Paper Trading Positions-First Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current basket-first Paper Trading open-positions flow with a brokerage-style positions-first monitor that keeps all legs visible, adds market-aware live refresh controls, and keeps basket payoff analytics collapsed below the main list.

**Architecture:** Keep portfolio math in `paper_portfolio.py` unchanged and refactor the view layer in `paper_trade_ui.py` around small helper functions. Add pure helper functions for row shaping and refresh decisions, then rebuild `render_portfolio_views()` so the `Open Positions` tab renders a summary strip, refresh controls, a flat positions list, and collapsed basket analytics in that order. `opmAI_app.py` only needs to pass `is_market_open()` into the shared renderer for the Positions and Paper Trading tabs.

**Tech Stack:** Python 3.9, Streamlit, pandas, Plotly, pytest

---

## Execution Context

- Preferred: execute in a dedicated worktree.
- Current repo note: this repository currently has no initial commit and is almost entirely untracked, so `git worktree` may not be available yet. If that is still true at execution time, work in the current workspace and avoid broad staging/commit operations.

## File Structure

- Modify: `paper_trade_ui.py`
  - Add pure helpers near the portfolio rendering section.
  - Refactor [`render_portfolio_views()`](/Users/caaniketh/Documents/Saved%20models/OMEGA%20with%20live%20option%20chain/paper_trade_ui.py#L1272) so the `Open Positions` tab becomes positions-first.
- Modify: `opmAI_app.py`
  - Update the Positions and Paper Trading tab call sites at [opmAI_app.py:26513](/Users/caaniketh/Documents/Saved%20models/OMEGA%20with%20live%20option%20chain/opmAI_app.py#L26513) and [opmAI_app.py:26656](/Users/caaniketh/Documents/Saved%20models/OMEGA%20with%20live%20option%20chain/opmAI_app.py#L26656) to pass market-open state into the shared renderer.
- Create: `tests/test_paper_trade_positions_view.py`
  - Unit-test pure helper functions for row shaping, quote freshness summaries, and refresh timing decisions.
- Keep unchanged unless required: `paper_portfolio.py`
  - Do not change persistence or accounting unless a helper field is absolutely necessary.

## Task 1: Add failing tests for positions-row shaping and quote freshness

**Files:**
- Create: `tests/test_paper_trade_positions_view.py`
- Modify later: `paper_trade_ui.py`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Write the failing test for row shaping**

```python
from paper_trade_ui import build_open_positions_display_rows


def test_build_open_positions_display_rows_includes_tags_and_pnl_fields():
    open_positions = [
        {
            "position_id": "pos-1",
            "underlying": "Nifty 50",
            "strike": 24300.0,
            "option_type": "CE",
            "basket_id": "basket-1",
            "strategy_label": "Iron Condor",
            "side": "LONG",
            "open_lots": 1,
            "expiry": "2026-04-09",
            "entry_price": 122.4,
            "current_price": 138.55,
            "current_value": 6927.5,
            "unrealized_pnl": 807.5,
            "realized_pnl_to_date": 0.0,
            "quote_source": "live_chain",
            "quote_timestamp": "2026-04-04T09:27:14+05:30",
        }
    ]

    rows = build_open_positions_display_rows(open_positions)

    assert rows[0]["instrument_label"] == "Nifty 50 24300 CE"
    assert rows[0]["basket_label"] == "basket-1"
    assert rows[0]["strategy_label"] == "Iron Condor"
    assert rows[0]["unrealized_pnl"] == 807.5
    assert rows[0]["total_pnl"] == 807.5
```

- [ ] **Step 2: Write the failing test for quote freshness summary**

```python
from paper_trade_ui import build_quote_freshness_summary


def test_build_quote_freshness_summary_counts_live_snapshot_and_stale_quotes():
    open_positions = [
        {"quote_source": "live_chain", "quote_timestamp": "2026-04-04T09:27:14+05:30"},
        {"quote_source": "canonical_snapshot", "quote_timestamp": "2026-04-04T09:27:10+05:30"},
        {"quote_source": "last_entry", "quote_timestamp": ""},
    ]

    summary = build_quote_freshness_summary(open_positions)

    assert summary["live_count"] == 1
    assert summary["snapshot_count"] == 1
    assert summary["stale_count"] == 1
    assert summary["badge"] == "MIXED"
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py -q
```

Expected:

- FAIL because `build_open_positions_display_rows` and `build_quote_freshness_summary` do not exist yet.

- [ ] **Step 4: Commit the failing tests if repo state is safe**

```bash
git add tests/test_paper_trade_positions_view.py
git commit -m "test: cover paper trade positions row helpers"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Task 2: Implement the row-shaping and freshness helpers

**Files:**
- Modify: `paper_trade_ui.py`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Write minimal helper implementations in `paper_trade_ui.py`**

Add small, pure helpers near the portfolio view section:

```python
def build_open_positions_display_rows(open_positions):
    rows = []
    for pos in open_positions or []:
        total_pnl = float(pos.get("unrealized_pnl") or 0.0) + float(pos.get("realized_pnl_to_date") or 0.0)
        rows.append(
            {
                "position_id": str(pos.get("position_id") or ""),
                "instrument_label": (
                    f"{pos.get('underlying')} {float(pos.get('strike') or 0.0):.0f} "
                    f"{str(pos.get('option_type') or '').upper()}"
                ).strip(),
                "basket_label": str(pos.get("basket_id") or ""),
                "strategy_label": str(pos.get("strategy_label") or "Custom Basket"),
                "side_label": "BUY" if str(pos.get("side") or "").upper() == "LONG" else "SELL",
                "quote_status": classify_quote_status(pos),
                "unrealized_pnl": float(pos.get("unrealized_pnl") or 0.0),
                "total_pnl": total_pnl,
                "position": dict(pos),
            }
        )
    return rows


def build_quote_freshness_summary(open_positions):
    ...
```

- [ ] **Step 2: Run the focused tests**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py -q
```

Expected:

- PASS for the new helper tests.

- [ ] **Step 3: Commit the helper implementation if repo state is safe**

```bash
git add paper_trade_ui.py tests/test_paper_trade_positions_view.py
git commit -m "feat: add paper trade row and freshness helpers"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Task 3: Add failing tests for market-aware auto-refresh decisions

**Files:**
- Modify: `tests/test_paper_trade_positions_view.py`
- Modify later: `paper_trade_ui.py`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Write the failing tests for the refresh policy helper**

```python
from paper_trade_ui import should_auto_refresh_positions_view


def test_should_auto_refresh_positions_view_requires_market_open_and_elapsed_interval():
    assert should_auto_refresh_positions_view(
        market_is_open=True,
        auto_refresh_enabled=True,
        interval_sec=5,
        last_refresh_ts=100.0,
        now_ts=106.0,
        has_open_positions=True,
    ) is True

    assert should_auto_refresh_positions_view(
        market_is_open=False,
        auto_refresh_enabled=True,
        interval_sec=5,
        last_refresh_ts=100.0,
        now_ts=106.0,
        has_open_positions=True,
    ) is False
```

- [ ] **Step 2: Run the focused tests to verify the new test fails**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py -q
```

Expected:

- FAIL because `should_auto_refresh_positions_view` does not exist yet.

- [ ] **Step 3: Commit the failing tests if repo state is safe**

```bash
git add tests/test_paper_trade_positions_view.py
git commit -m "test: cover paper trade refresh policy"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Task 4: Implement market-aware refresh state and control helpers

**Files:**
- Modify: `paper_trade_ui.py`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Implement a pure refresh policy helper**

```python
def should_auto_refresh_positions_view(
    *,
    market_is_open,
    auto_refresh_enabled,
    interval_sec,
    last_refresh_ts,
    now_ts,
    has_open_positions,
):
    if not market_is_open or not auto_refresh_enabled or not has_open_positions:
        return False
    return (float(now_ts) - float(last_refresh_ts or 0.0)) >= max(int(interval_sec or 5), 1)
```

- [ ] **Step 2: Add a small UI helper for panel-scoped refresh controls**

The helper should:

- use `panel_key`-scoped session keys
- render `Refresh Live Prices`
- render `Auto-refresh`
- render an interval input
- show market status and freshness summary
- update `last_refresh_ts` before calling `st.rerun()`

Suggested session keys:

```python
auto_key = f"{panel_key}_positions_auto_refresh"
interval_key = f"{panel_key}_positions_refresh_interval"
last_key = f"{panel_key}_positions_last_refresh_ts"
```

- [ ] **Step 3: Run the focused tests**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py -q
```

Expected:

- PASS for the helper tests.

- [ ] **Step 4: Commit the refresh helper implementation if repo state is safe**

```bash
git add paper_trade_ui.py tests/test_paper_trade_positions_view.py
git commit -m "feat: add paper trade refresh controls helpers"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Task 5: Refactor the Open Positions tab into a positions-first layout

**Files:**
- Modify: `paper_trade_ui.py:1272-1388`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Replace the current basket-first open-positions section with helper-driven rendering**

Refactor [`render_portfolio_views()`](/Users/caaniketh/Documents/Saved%20models/OMEGA%20with%20live%20option%20chain/paper_trade_ui.py#L1272) so `tabs[0]` renders in this order:

1. expanded summary strip including Unrealized and Realized P&L
2. refresh controls
3. `Open Option Positions` heading
4. flat positions list using `build_open_positions_display_rows(...)`
5. basket summaries section below, with `st.expander(..., expanded=False)`

- [ ] **Step 2: Reuse existing close controls inside each main-list row**

Move the current close workflow from the nested basket leg expanders into the main positions list rows:

```python
close_intent = "SELL_TO_CLOSE" if str(pos.get("side") or "").upper() == "LONG" else "BUY_TO_CLOSE"
```

Keep:

- close price input
- close lots input
- close button
- `portfolio.close_position(...)`
- `st.rerun()` on success

- [ ] **Step 3: Remove the redundant bottom `Open Legs` dataframe**

Delete or fully replace the block currently starting at [`paper_trade_ui.py:1360`](/Users/caaniketh/Documents/Saved%20models/OMEGA%20with%20live%20option%20chain/paper_trade_ui.py#L1360) because the main positions list now serves that purpose.

- [ ] **Step 4: Keep basket payoff analytics below the main list**

Preserve:

- `group_open_positions_by_basket(...)`
- `build_portfolio_basket_analysis(...)`
- `_render_basket_strategy_summary(...)`
- `render_basket_payoff_chart(...)`
- `render_basket_payoff_table(...)`

But change basket expanders to:

```python
with st.expander(header, expanded=False):
    ...
```

and do not re-render full basket legs inside them by default.

- [ ] **Step 5: Run the focused tests**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py -q
```

Expected:

- PASS.

- [ ] **Step 6: Commit the layout refactor if repo state is safe**

```bash
git add paper_trade_ui.py tests/test_paper_trade_positions_view.py
git commit -m "feat: make paper trade positions view brokerage-style"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Task 6: Thread market-open state into both shared portfolio views

**Files:**
- Modify: `opmAI_app.py:26513-26514`
- Modify: `opmAI_app.py:26656-26657`
- Modify: `paper_trade_ui.py`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Extend the renderer signature**

Update the shared renderer signature:

```python
def render_portfolio_views(
    portfolio: PaperPortfolio,
    *,
    quote_map: Mapping[str, Any],
    panel_key: str,
    market_is_open: bool,
) -> None:
```

- [ ] **Step 2: Pass `is_market_open()` into the shared renderer from both tabs**

Update both call sites in `opmAI_app.py`:

```python
quote_map = build_portfolio_quote_map(paper.get_open_positions(), _portfolio_quote_getter)
render_portfolio_views(
    paper,
    quote_map=quote_map,
    panel_key="paper_trade_tab",
    market_is_open=is_market_open(),
)
```

Apply the same change to the `Positions` tab renderer call.

- [ ] **Step 3: Run the focused unit tests and a syntax check**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py -q
python3 -m py_compile paper_trade_ui.py opmAI_app.py
```

Expected:

- pytest: PASS
- py_compile: no output

- [ ] **Step 4: Commit the call-site wiring if repo state is safe**

```bash
git add opmAI_app.py paper_trade_ui.py tests/test_paper_trade_positions_view.py
git commit -m "feat: wire market-aware refresh into portfolio views"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Task 7: Run regression checks and manual UI verification

**Files:**
- Modify only if regressions are found
- Test: `tests/test_scan_to_ticket_routing.py`
- Test: `tests/test_paper_portfolio_engine.py`
- Test: `tests/test_paper_trade_positions_view.py`

- [ ] **Step 1: Run the focused regression suite**

Run:

```bash
pytest tests/test_paper_trade_positions_view.py tests/test_scan_to_ticket_routing.py tests/test_paper_portfolio_engine.py -q
```

Expected:

- PASS

- [ ] **Step 2: Run a manual Streamlit smoke test**

Run:

```bash
streamlit run opmAI_app.py
```

Verify manually:

- open option legs are visible immediately on the Paper Trading main page
- row P&L is green/red correctly for long and short positions
- row details can be toggled without cluttering the list
- refresh button updates the last-refresh label
- auto-refresh pauses or shows paused state when the market is closed
- basket summaries remain available below the list and open collapsed
- payoff chart and payoff table still render when a basket is expanded
- close actions still work from the main positions list

- [ ] **Step 3: Fix any regression with the same TDD loop before continuing**

For each regression:

1. add or update a failing test first
2. run it to observe failure
3. make the smallest fix
4. rerun tests

- [ ] **Step 4: Commit the verified result if repo state is safe**

```bash
git add paper_trade_ui.py opmAI_app.py tests/test_paper_trade_positions_view.py
git commit -m "feat: complete paper trading positions-first redesign"
```

If the repository still has no safe commit baseline, skip the commit and note the skip in working notes.

## Notes for the Implementer

- Keep the changes DRY and localized; avoid moving basket analysis math out of the current helpers.
- Prefer pure helper functions for anything that can be tested without Streamlit widgets.
- Use `panel_key`-scoped session state keys so the shared renderer can work safely in both the Positions tab and the Paper Trading tab.
- Do not silently treat fallback quotes as live quotes; preserve explicit freshness labeling.
- If `paper_portfolio.py` starts to look necessary, stop and justify the change before touching persistence or accounting.
