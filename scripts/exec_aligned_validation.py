"""
scripts/exec_aligned_validation.py
===================================
Execution-aligned replay of the filtered CE x DTE=3-5 strategy.

SCENARIOS
---------
  CLOSE→CLOSE               Original backtest. Entry = CLOSE(T), Exit = CLOSE(T+1).
                             Not achievable in live trading: the signal is only
                             confirmed after the close, and the market is shut.

  CLOSE→OPEN(T+1)           Overnight-only hold. Entry = CLOSE(T), Exit = OPEN(T+1).
                             Tests whether the overnight move is favourable.

  OPEN(T+1)→OPEN(T+2) raw  Raw exec-aligned. Enter at market open T+1, exit at market
                             open T+2. Ignores the expiry-spanning problem.

  OPEN(T+1)→OPEN(T+2)      *** PRIMARY METRIC — CORRECTED EXEC-ALIGNED ***
    [CORRECTED]              Same as raw, but applies an expiry-spanning rule:
                               If T+2 >= expiry date → exit at CLOSE(T+1) instead.
                             Rationale: a live trader must close before expiry to avoid
                             holding through settlement. All 32 trades where T+2 lands
                             on or after expiry (mostly DTE=4 over weekends) use the
                             T+1 intraday close as the exit instead.
                             This is the number that matches the audit report.

  OPEN(T+1)→CLOSE(T+1)     Intraday-only hold. Enter at T+1 open, exit at T+1 close
                             same session. Requires two orders per day. Included for
                             reference; not the primary metric.

Data: NSEBhavCopyProvider returns full OHLCV per contract per day.
Trade list: 137 ATM-only CE×DTE=3-5 trades (2024-01-01 to 2026-03-20).
"""

from __future__ import annotations

import argparse
import sys
import os
import datetime
import json
import logging
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from eval.real_data_validation import _get_provider
from eval.cost_model import IndiaOptionsCostModel
from eval.exec_aligned_reference import compute_short_call_pnl, resolve_historical_schedule

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


OUTROOT   = "omega_data/validation/filtered_CE_DTE3-5"
DEFAULT_EXEC_OUTDIR = "omega_data/validation/exec_aligned"
LOT_SIZE  = 65

BATCH_WINDOWS = [
    ('2024-H1', '2024-01-01', '2024-06-30'),
    ('2024-H2', '2024-07-01', '2024-12-31'),
    ('2025-H1', '2025-01-01', '2025-06-30'),
    ('2025-H2', '2025-07-01', '2025-12-31'),
    ('2026-Q1', '2026-01-01', '2026-03-31'),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_filtered_trades() -> pd.DataFrame:
    """Load all filtered CE x DTE=3-5 ATM-only trades."""
    csvs = sorted(glob.glob(f"{OUTROOT}/*/trades_*.csv"))
    dfs = [pd.read_csv(c) for c in csvs]
    all_df = pd.concat(dfs, ignore_index=True)
    all_df['trade_date'] = pd.to_datetime(all_df['trade_date'])
    all_df['atm_dist'] = abs(all_df['moneyness'] - 1.0)
    atm_only = (
        all_df
        .loc[all_df.groupby('trade_date')['atm_dist'].idxmin()]
        .copy()
        .sort_values('trade_date')
        .reset_index(drop=True)
    )
    logger.info(f"Loaded {len(atm_only)} ATM-only filtered trades")
    return atm_only


def fetch_price(provider, strike: float, option_type: str, expiry_date: str,
                target_date: datetime.date, price_field: str = 'close') -> float | None:
    """
    Fetch a single price field (open/close/high/low) for a contract on a given date.
    Returns None when the data is unavailable.
    """
    key = f"NSE_BHAV|NIFTY|{strike:.1f}|{option_type}|{expiry_date}"
    from_dt = (target_date - datetime.timedelta(days=2)).isoformat()
    to_dt   = (target_date + datetime.timedelta(days=2)).isoformat()
    try:
        df = provider.get_expired_historical_candle_data(
            expired_instrument_key=key,
            interval='day',
            from_date=from_dt,
            to_date=to_dt,
        )
        if df is None or df.empty:
            return None
        for _, row in df.iterrows():
            row_date = row['datetime']
            if isinstance(row_date, pd.Timestamp):
                row_date = row_date.date()
            elif isinstance(row_date, str):
                row_date = datetime.date.fromisoformat(str(row_date)[:10])
            if row_date == target_date:
                val = float(row.get(price_field, 0))
                return val if val > 0 else None
        return None
    except Exception as e:
        logger.debug(f"Fetch failed {key} {target_date} [{price_field}]: {e}")
        return None


def next_trading_day(from_date: datetime.date, provider,
                     strike: float, otype: str, expiry: str,
                     max_lookahead: int = 5) -> tuple[datetime.date | None, float | None, float | None]:
    """
    Find the next calendar day >= from_date that has bhavcopy data for this contract.
    Returns (actual_date, open_price, close_price) or (None, None, None).
    """
    for offset in range(0, max_lookahead):
        cand = from_date + datetime.timedelta(days=offset)
        if cand.weekday() >= 5:           # skip weekends
            continue
        o = fetch_price(provider, strike, otype, expiry, cand, 'open')
        if o is not None:
            c = fetch_price(provider, strike, otype, expiry, cand, 'close')
            return cand, o, c
    return None, None, None


def compute_pnl(entry_price: float, exit_price: float, lot_size: int,
                entry_date: datetime.date, moneyness: float, cost_model) -> tuple:
    """
    Short-call P&L:
      Gross = (entry_price - exit_price) × lot_size
      Net   = Gross − round_trip_costs
    """
    gross = (entry_price - exit_price) * lot_size
    costs = cost_model.round_trip_cost(
        entry_premium=entry_price,
        exit_premium=exit_price,
        lot_size=lot_size,
        trade_date=entry_date,
        moneyness=moneyness,
    )
    return round(gross, 2), round(gross - costs.total, 2), round(costs.total, 2)


def _sharpe(pnl: pd.Series) -> float:
    pnl = pnl.dropna()
    if len(pnl) < 2 or pnl.std() == 0:
        return 0.0
    return float(pnl.mean() / pnl.std() * np.sqrt(252))


def _max_drawdown(pnl: pd.Series) -> float:
    cs = pnl.dropna().cumsum()
    return float((cs.cummax() - cs).max())


def _scenario_metrics(pnl: pd.Series, n_total: int, n_years: float) -> dict:
    pnl = pnl.dropna()
    n = len(pnl)
    if n == 0:
        return {}
    return {
        'n_trades':      int(n),
        'n_total':       int(n_total),
        'sharpe':        round(_sharpe(pnl), 3),
        'win_rate':      round(float((pnl > 0).mean() * 100), 1),
        'avg_pnl':       round(float(pnl.mean()), 0),
        'total_pnl':     round(float(pnl.sum()), 0),
        'ann_pnl':       round(float(pnl.sum() / n_years), 0),
        'max_drawdown':  round(_max_drawdown(pnl), 0),
        'worst_trade':   round(float(pnl.min()), 0),
        'p5_loss':       round(float(pnl.quantile(0.05)), 0),
    }


def _batch_metrics(df: pd.DataFrame, col: str) -> dict:
    """Return per-batch Sharpes and positive-batch count for a P&L column."""
    df = df.copy()
    df['trade_date_dt'] = pd.to_datetime(df['trade_date'])
    results = {}
    sharpes = []
    for name, start, end in BATCH_WINDOWS:
        mask = (df['trade_date_dt'] >= start) & (df['trade_date_dt'] <= end)
        pnl = df.loc[mask, col].dropna()
        if len(pnl) < 4:
            results[name] = None
            continue
        s = _sharpe(pnl)
        results[name] = {
            'n':        int(len(pnl)),
            'sharpe':   round(s, 3),
            'win_rate': round(float((pnl > 0).mean() * 100), 1),
            'total_pnl': round(float(pnl.sum()), 0),
        }
        sharpes.append(s)
    n_pos = sum(1 for s in sharpes if s > 0)
    return {
        'batches':           results,
        'batch_sharpes':     [round(s, 3) for s in sharpes],
        'positive_batches':  n_pos,
        'total_batches':     len(sharpes),
        'min_batch_sharpe':  round(min(sharpes), 3) if sharpes else None,
    }


# ── Main data collection pass ─────────────────────────────────────────────────

def run_exec_aligned_validation(outdir: str = DEFAULT_EXEC_OUTDIR) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("EXECUTION-ALIGNED VALIDATION: CE x DTE=3-5 (ATM only)")
    logger.info("=" * 70)

    trades    = load_filtered_trades()
    provider  = _get_provider('bhavcopy')
    cost_model = IndiaOptionsCostModel()
    os.makedirs(outdir, exist_ok=True)

    n_miss_t1 = 0
    n_miss_t2 = 0
    total = len(trades)
    results = []

    logger.info(f"Processing {total} trades (fetching OHLC for T+1 and T+2)...")

    for idx, row in trades.iterrows():
        trade_dt   = row['trade_date'].date()
        strike     = float(row['strike'])
        otype      = str(row['option_type'])
        expiry     = str(row['expiry_date'])
        expiry_dt  = datetime.date.fromisoformat(expiry)
        moneyness  = float(row['moneyness'])
        lot_size   = int(row['lot_size'])

        entry_close_T  = float(row['market_price'])   # CLOSE(T) — original backtest entry
        exit_close_T1  = float(row['next_day_close'])  # CLOSE(T+1) — original backtest exit
        pnl_net_cc     = float(row['next_day_pnl_net'])

        schedule = resolve_historical_schedule(
            provider=provider,
            signal_date=trade_dt,
            strike=strike,
            option_type=otype,
            expiry_date=expiry,
            max_lookahead=5,
        )

        t1_date = datetime.date.fromisoformat(schedule["t1_date"]) if schedule["t1_date"] else None
        t2_date = datetime.date.fromisoformat(schedule["t2_date"]) if schedule["t2_date"] else None
        open_T1 = schedule["t1_open"]
        close_T1 = schedule["t1_close"]
        open_T2 = schedule["t2_open"]

        if open_T1 is None:
            n_miss_t1 += 1

        if open_T2 is None:
            n_miss_t2 += 1

        # ── Expiry-spanning flag ─────────────────────────────────────────────
        t2_spans_expiry = schedule["exit_rule"] == "close_T1"

        # ── Compute P&L for all scenarios ────────────────────────────────────

        # Scenario S1: CLOSE(T) → OPEN(T+1)
        pnl_net_co = None
        if open_T1 is not None:
            _, pnl_net_co, _ = compute_short_call_pnl(
                entry_close_T, open_T1, lot_size, trade_dt, moneyness, cost_model
            )

        # Scenario S2: OPEN(T+1) → OPEN(T+2)  [raw — no expiry rule]
        pnl_net_oo_raw = None
        if open_T1 is not None and open_T2 is not None:
            _, pnl_net_oo_raw, _ = compute_short_call_pnl(
                open_T1, open_T2, lot_size, t1_date, moneyness, cost_model
            )

        # Scenario S3: OPEN(T+1) → CLOSE(T+1)  [intraday]
        pnl_net_oc = None
        if open_T1 is not None and close_T1 is not None:
            _, pnl_net_oc, _ = compute_short_call_pnl(
                open_T1, close_T1, lot_size, t1_date, moneyness, cost_model
            )

        # ── PRIMARY METRIC: CORRECTED EXEC-ALIGNED ──────────────────────────
        # Rule:
        #   Normal case     → OPEN(T+1) → OPEN(T+2)         [pnl_net_oo_raw]
        #   Expiry-spanning → OPEN(T+1) → CLOSE(T+1)        [pnl_net_oc]
        if schedule["exit_rule"] == 'open_T2' and pnl_net_oo_raw is not None:
            pnl_net_corr       = pnl_net_oo_raw
            corr_exit_used     = 'open_T2'
            corr_exit_price    = open_T2
        elif schedule["exit_rule"] == 'close_T1' and pnl_net_oc is not None:
            pnl_net_corr       = pnl_net_oc
            corr_exit_used     = 'close_T1'
            corr_exit_price    = close_T1
        else:
            pnl_net_corr       = None
            corr_exit_used     = None
            corr_exit_price    = None

        results.append({
            # Identity
            'trade_date':        trade_dt.isoformat(),
            'expiry':            expiry,
            'strike':            strike,
            'moneyness':         round(moneyness, 6),
            'lot_size':          lot_size,
            # Fetched prices
            't1_date':           t1_date.isoformat() if t1_date else None,
            't2_date':           t2_date.isoformat() if t2_date else None,
            'entry_close_T':     entry_close_T,
            'open_T1':           open_T1,
            'close_T1':          close_T1,
            'exit_close_T1':     exit_close_T1,
            'open_T2':           open_T2,
            # Expiry-spanning flag
            't2_spans_expiry':   t2_spans_expiry,
            # ── Scenario P&L columns ──
            # S0: original backtest
            'pnl_net_cc':        pnl_net_cc,
            # S1: close-to-open
            'pnl_net_co':        pnl_net_co,
            # S2: open-to-open raw
            'pnl_net_oo_raw':    pnl_net_oo_raw,
            # S3: intraday open-to-close
            'pnl_net_oc':        pnl_net_oc,
            # S4: *** corrected exec-aligned (PRIMARY) ***
            'pnl_net_corr':      pnl_net_corr,
            'corr_exit_used':    corr_exit_used,
            'corr_exit_price':   corr_exit_price,
        })

        if (idx + 1) % 20 == 0:
            logger.info(f"  {idx + 1}/{total} trades processed")

    df = pd.DataFrame(results)
    csv_path = os.path.join(outdir, "exec_aligned_trades.csv")
    df.to_csv(csv_path, index=False)

    n_spans = int(df['t2_spans_expiry'].sum())
    logger.info(f"Saved {len(df)} trades → {csv_path}")
    logger.info(f"T+1 open missing  : {n_miss_t1}/{total}")
    logger.info(f"T+2 open missing  : {n_miss_t2}/{total}")
    logger.info(f"Trades using expiry-spanning rule (exit at T+1 close): {n_spans}/{total}")
    return df


# ── Reporting ─────────────────────────────────────────────────────────────────

def build_summary(df: pd.DataFrame) -> dict:
    """
    Compute metrics for all five scenarios and return as a single dict.
    The corrected exec-aligned is promoted as 'primary'.
    """
    n_total  = len(df)
    n_years  = (
        pd.to_datetime(df['trade_date']).max() -
        pd.to_datetime(df['trade_date']).min()
    ).days / 365.25

    scenarios = {
        'S0_close_to_close':           'pnl_net_cc',
        'S1_close_to_open_T1':         'pnl_net_co',
        'S2_open_T1_to_open_T2_raw':   'pnl_net_oo_raw',
        'S3_open_T1_to_close_T1':      'pnl_net_oc',
        'S4_corrected_exec_aligned':   'pnl_net_corr',   # PRIMARY
    }

    summary = {
        'strategy':   'Short 1 ATM Nifty CE | DTE=3-5 | 2024-01-01 to 2026-03-20',
        'n_total':    n_total,
        'n_years':    round(n_years, 3),
        'n_expiry_spanning': int(df['t2_spans_expiry'].sum()),
        'primary_scenario': 'S4_corrected_exec_aligned',
        'scenarios': {},
        'batch_stability': {},
    }

    for key, col in scenarios.items():
        summary['scenarios'][key] = _scenario_metrics(df[col], n_total, n_years)

    # Batch breakdown for every scenario
    for key, col in scenarios.items():
        summary['batch_stability'][key] = _batch_metrics(df, col)

    return summary


def print_report(df: pd.DataFrame, summary: dict) -> None:
    """Print a human-readable side-by-side comparison."""

    n_spans = summary['n_expiry_spanning']
    print("\n" + "=" * 80)
    print("  EXECUTION-ALIGNED VALIDATION RESULTS")
    print(f"  {summary['strategy']}")
    print(f"  Trades total: {summary['n_total']} | Period: {summary['n_years']:.2f} years")
    print(f"  Expiry-spanning trades (use T+1 close): {n_spans}/{summary['n_total']}")
    print("=" * 80)

    labels = {
        'S0_close_to_close':           'CLOSE→CLOSE              [original backtest, not achievable live]',
        'S1_close_to_open_T1':         'CLOSE→OPEN(T+1)          [overnight only]',
        'S2_open_T1_to_open_T2_raw':   'OPEN(T+1)→OPEN(T+2)      [raw, no expiry rule]',
        'S3_open_T1_to_close_T1':      'OPEN(T+1)→CLOSE(T+1)     [intraday same day]',
        'S4_corrected_exec_aligned':   'OPEN(T+1)→OPEN(T+2)*     [CORRECTED EXEC-ALIGNED — PRIMARY]',
    }

    for key, label in labels.items():
        m = summary['scenarios'].get(key, {})
        if not m:
            continue
        primary_marker = ' ◄◄◄' if key == 'S4_corrected_exec_aligned' else ''
        print(f"\n{'─'*70}")
        print(f"  {label}{primary_marker}")
        print(f"{'─'*70}")
        print(f"  Trades       : {m['n_trades']} / {m['n_total']}")
        print(f"  Sharpe (ann) : {m['sharpe']:.3f}")
        print(f"  Win rate     : {m['win_rate']:.1f}%")
        print(f"  Avg P&L      : Rs {m['avg_pnl']:,.0f}")
        print(f"  Total P&L    : Rs {m['total_pnl']:,.0f}")
        print(f"  Ann P&L      : Rs {m['ann_pnl']:,.0f}")
        print(f"  Max drawdown : Rs {m['max_drawdown']:,.0f}")
        print(f"  Worst trade  : Rs {m['worst_trade']:,.0f}")
        print(f"  P5 loss      : Rs {m['p5_loss']:,.0f}")

    # Batch stability for corrected scenario
    bs = summary['batch_stability']['S4_corrected_exec_aligned']
    print(f"\n{'='*70}")
    print("  CORRECTED EXEC-ALIGNED BATCH STABILITY")
    print(f"{'='*70}")
    for name, b in bs['batches'].items():
        if b is None:
            print(f"  {name}: insufficient data")
            continue
        print(f"  {name}: n={b['n']:3d}  Sharpe={b['sharpe']:+.3f}  "
              f"Win={b['win_rate']:.0f}%  P&L=Rs {b['total_pnl']:,.0f}")
    print(f"\n  Positive batches : {bs['positive_batches']} / {bs['total_batches']}")
    print(f"  Min batch Sharpe : {bs['min_batch_sharpe']:+.3f}")

    # Note on the expiry rule
    print(f"\n  * Expiry rule: {n_spans} trades exit at T+1 close (OPEN→CLOSE intraday)")
    print(f"    because their T+2 date falls on or after expiry.")
    print(f"    Remaining {summary['n_total'] - n_spans} trades exit normally at T+2 open.")


# ── Entry point ───────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execution-aligned validator for the filtered CE DTE=3-5 baseline")
    parser.add_argument(
        "--outdir",
        default=DEFAULT_EXEC_OUTDIR,
        help=f"Output directory for exec-aligned artifacts (default: {DEFAULT_EXEC_OUTDIR})",
    )
    return parser


if __name__ == "__main__":
    cli_args = _build_arg_parser().parse_args()

    df      = run_exec_aligned_validation(outdir=cli_args.outdir)
    summary = build_summary(df)
    print_report(df, summary)

    json_path = os.path.join(cli_args.outdir, "exec_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"\nArtifacts saved:")
    logger.info(f"  CSV  : {os.path.join(cli_args.outdir, 'exec_aligned_trades.csv')}")
    logger.info(f"  JSON : {json_path}")

    # ── Final summary block for the official paper-trading baseline ──────────
    m = summary['scenarios']['S4_corrected_exec_aligned']
    bs = summary['batch_stability']['S4_corrected_exec_aligned']
    print("\n" + "=" * 70)
    print("  OFFICIAL PAPER-TRADING BASELINE")
    print("  Scenario: CORRECTED EXEC-ALIGNED — OPEN(T+1) → OPEN(T+2) / CLOSE(T+1)")
    print("=" * 70)
    print(f"  Trades           : {m['n_trades']}")
    print(f"  Sharpe           : {m['sharpe']:.3f}")
    print(f"  Win rate         : {m['win_rate']:.1f}%")
    print(f"  Avg P&L/trade    : Rs {m['avg_pnl']:,.0f}")
    print(f"  Total P&L        : Rs {m['total_pnl']:,.0f}")
    print(f"  Ann P&L          : Rs {m['ann_pnl']:,.0f}")
    print(f"  Max drawdown     : Rs {m['max_drawdown']:,.0f}")
    print(f"  Worst trade      : Rs {m['worst_trade']:,.0f}")
    print(f"  Batch Sharpes    : {bs['batch_sharpes']}")
    print(f"  Positive batches : {bs['positive_batches']}/{bs['total_batches']}")
    print(f"  Min batch Sharpe : {bs['min_batch_sharpe']:+.3f}")
    print("=" * 70)
