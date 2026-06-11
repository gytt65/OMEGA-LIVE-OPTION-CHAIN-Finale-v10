# Paper Trading Positions-First Redesign

Date: 2026-04-04
Status: Approved design, pending user review of written spec
Primary files:
- `paper_trade_ui.py`
- `opmAI_app.py`
- `paper_portfolio.py`

## Summary

Redesign the Paper Trading tab so open option legs are always visible on the main page in a brokerage-style positions view. Move the basket legs out of the current basket-first expander flow and into a flat live positions list with clear green/red P&L, visible live price freshness, manual refresh, and optional auto-refresh while the market is open.

Strategy summaries and payoff analytics remain available, but they move below the live positions list and are collapsed by default under basket summaries.

## Why This Change

The current Paper Trading experience is basket-first:

- open positions are grouped into basket expanders
- the strategy summary appears before the legs
- payoff chart and payoff table appear before the user can quickly scan all live legs
- the current screen does not feel like a real brokerage positions page during live market tracking

The requested target experience is closer to broker positions screens such as Upstox, Groww, and Zerodha:

- show all open option legs immediately
- show live price and P&L clearly
- use green/red visual treatment for profit/loss
- preserve strategy context without hiding the main positions list
- make live quote freshness visible and user-controllable

## Goals

1. Make open option legs always visible on the main Paper Trading page.
2. Place the live positions list above basket summaries, payoff charts, and payoff tables.
3. Preserve basket and strategy context through compact row tags and collapsed basket summaries below.
4. Add clear live quote freshness controls:
   - manual refresh button
   - auto-refresh toggle
   - auto-refresh interval selector
   - market-open aware behavior
5. Make the screen feel professional and readable during live monitoring.
6. Keep advanced analytics available through toggles instead of always-on visual clutter.

## Non-Goals

1. Do not change portfolio accounting or P&L math unless needed for presentation.
2. Do not redesign the basket-building workbench in the scan/trade workflow.
3. Do not replace the existing payoff engine.
4. Do not add broker integration beyond the quote refresh behavior already supported by the app.

## Current Relevant Structure

### Current UI flow

`render_portfolio_views()` in `paper_trade_ui.py` currently renders:

1. top metrics
2. `Open Positions` tab
3. basket expander per grouped basket
4. strategy summary
5. payoff chart
6. payoff table
7. basket legs inside each basket expander
8. a separate `Open Legs` dataframe at the bottom

This means the leg visibility is technically present, but too late in the visual hierarchy and detached from the main basket/strategy context.

### Current quote flow

`opmAI_app.py` already provides a quote pipeline through:

- `_live_quote_for_contract()`
- `_snapshot_quote_for_contract()`
- `_resolve_contract_quote_snapshot()`
- `_portfolio_quote_getter()`

This is enough to support a better refresh surface without rebuilding the quote system.

## Proposed UX

## 1. Page hierarchy

Within the Paper Trading tab, keep the existing tabs structure, but change the content of `Open Positions` so the hierarchy becomes:

1. portfolio summary strip
2. live refresh control strip
3. open option positions list
4. basket summaries section
5. closed trades / weekly review / settings tabs unchanged

### Portfolio summary strip

Keep the current metrics and tighten them into a brokerage-style strip:

- Starting Capital
- Cash
- Blocked Margin
- Free Cash
- Total P&L
- Unrealized P&L
- Realized P&L

If space is limited, keep the first five visible and move Unrealized / Realized into the detailed summary area immediately below.

### Refresh control strip

Add a compact control row above the live positions list:

- `Refresh Live Prices` button
- `Auto-refresh` toggle
- `Interval` selectbox or slider
- `Market Status` badge
- `Last Refresh` text
- `Quote Freshness` summary

Expected behavior:

- when market is open, auto-refresh defaults to enabled
- when market is closed, auto-refresh defaults to disabled or visibly paused
- manual refresh always remains available
- if quotes are stale or fallback-only, show that clearly instead of presenting them as live

## 2. Open option positions list

Replace the current visual emphasis on basket expanders with a single main list that shows every open leg immediately.

### Default density

Use the approved medium-density layout by default.

Each row should display:

- Instrument: `UNDERLYING STRIKE CE/PE`
- Basket tag
- Strategy tag
- Side: `BUY` or `SELL`
- Lots
- Expiry
- Entry price
- Live price
- Current value
- Unrealized P&L
- Total P&L if applicable
- Details toggle
- Close action controls

### Row visual style

- Use green for positive P&L and red for negative P&L
- Use neutral gray for flat or unavailable values
- Keep tags compact and readable
- Keep row spacing denser than cards, closer to a brokerage positions grid
- Preserve strong numeric alignment for price and P&L columns

### Row details toggle

Each row gets an expand/toggle affordance to reveal optional advanced information:

- fair value current
- model gap
- quote source
- quote timestamp
- source model
- source scan
- margin used
- realized P&L to date

The advanced details are hidden by default so the main list stays readable.

### Close controls

Retain close workflows from the current basket leg view:

- close price input
- lots to close input
- close button with correct intent label

These controls should be available from the live positions list rather than requiring the user to open basket-level expanders first.

## 3. Basket summaries section

Keep basket intelligence, but move it below the open positions list and collapse it by default.

Each basket summary expander should show:

- basket name / strategy label
- combined unrealized P&L
- combined total P&L
- current model gap
- quote source summary
- strategy summary cards
- payoff chart
- payoff table

### Important layout rule

Do not duplicate the full legs table inside each basket summary by default.

Reason:

- the legs are already visible above
- repeating the full leg list adds clutter
- the basket section should focus on strategy-level analytics, not re-explaining the positions list

If needed later, a secondary `Show basket legs` toggle can be added, but it is not part of this redesign target.

## 4. Live refresh behavior

## Quote source priority

Keep the existing quote resolution order:

1. live chain quote
2. canonical snapshot quote
3. fallback to stored/entry price

## Manual refresh

The `Refresh Live Prices` button should:

- force a rerun
- rebuild the portfolio quote map using `_portfolio_quote_getter()`
- update a visible last-refresh timestamp in session state

## Auto-refresh

Auto-refresh should:

- rerun only when the market is open
- use a user-configurable interval, with a sane default such as 5s or 10s
- expose paused state when market is closed
- avoid pretending a rerun means quotes are fresh if the underlying source still falls back

## Freshness indicators

At both summary and row level, surface freshness clearly:

- fresh live quote
- snapshot quote
- stale / fallback quote

This can be expressed using compact labels such as:

- `LIVE`
- `SNAPSHOT`
- `STALE`

And optional timestamp text such as `09:27:14 IST`.

## 5. Data and component changes

## `paper_trade_ui.py`

Primary work happens here.

Add or refactor helpers to support:

- top refresh controls rendering
- positions-first rows or row cards
- optional row-level details rendering
- basket analytics section rendered below positions
- freshness badges / quote metadata display

Likely changes:

- split current `render_portfolio_views()` open-positions section into smaller rendering helpers
- introduce a dedicated `render_open_positions_main_list(...)`
- introduce a refresh-controls helper
- keep `group_open_positions_by_basket(...)` and `build_portfolio_basket_analysis(...)`
- reduce or remove the current bottom-of-page `Open Legs` dataframe once the main positions list replaces it

## `opmAI_app.py`

Keep quote retrieval functions intact and add minimal session-state support for:

- paper trading auto-refresh toggle
- interval
- last manual refresh timestamp

The Paper Trading tab should pass the updated quote map into `render_portfolio_views()` just as it does now, but with refresh-state support for the new controls.

## `paper_portfolio.py`

Portfolio math should remain mostly unchanged.

Possible additions only if needed:

- helper fields for cleaner row display
- convenience accessors for realized + unrealized totals per leg

Avoid changing persistence schema unless absolutely necessary.

## Error handling

The UI should degrade gracefully when:

- no open positions exist
- quote fetch returns no live data
- live chain expiry does not match the contract expiry
- market is closed
- quote timestamps are missing

Expected user-facing behavior:

- no crashes
- no misleading fresh/live labels
- stale values still show, but clearly marked

## Testing Strategy

Add or update tests around:

1. quote resolution / stale fallback behavior
2. grouping logic still producing correct basket summaries
3. refresh controls state behavior where possible
4. row-level display helpers for long vs short P&L signs
5. close-position actions from the positions-first layout

Priority existing test files:

- `tests/test_paper_portfolio_engine.py`
- `tests/test_scan_to_ticket_routing.py`

Manual verification checklist:

1. Open Paper Trading with active positions and confirm all legs are immediately visible.
2. Confirm legs appear above basket summaries.
3. Confirm positive P&L renders green and negative P&L renders red.
4. Confirm row details can be shown/hidden without affecting the main list.
5. Confirm manual refresh updates timestamps.
6. Confirm auto-refresh only runs when market is open.
7. Confirm stale quote fallback is labeled correctly.
8. Confirm close actions still execute successfully.
9. Confirm basket payoff charts and payoff tables still render when expanded.

## Implementation Notes

Recommended implementation order:

1. Refactor open positions rendering into dedicated helpers.
2. Add refresh-state and controls.
3. Build the positions-first list.
4. Move basket analytics below the list.
5. Remove redundant `Open Legs` bottom table.
6. Add tests.
7. Run focused verification.

## Open Questions Resolved During Design

1. Main structure: flat brokerage-style positions list first.
2. Default row density: medium.
3. Basket strategy/payoff analytics: collapsed by default below the main positions list.

## References

These references informed the brokerage-style hierarchy and P&L emphasis:

- Upstox Help Center: https://upstox.com/help-center/t-255127/
- Groww Help Center: https://groww.in/help/index.php
- Zerodha Support: https://support.zerodha.com/category/trading-and-markets/general-kite/kite-holdings/articles/intraday-trades-average
