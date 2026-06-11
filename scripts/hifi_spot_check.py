#!/usr/bin/env python3
"""
scripts/hifi_spot_check.py
──────────────────────────
High-fidelity spot-check validator for two specific windows.

Overrides the global _nirv_model in eval.real_data_validation to use
n_paths=10000, n_bootstrap=200 (20× / 40× improvement over fast-val
500/5), runs both windows independently, and writes comparison artefacts
to omega_data/validation/hifi_spot_check/.

Usage:
    python3 scripts/hifi_spot_check.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger('hifi_spot_check')

# ── NIRV settings ─────────────────────────────────────────────────────────
HIFI_N_PATHS     = 10_000
HIFI_N_BOOTSTRAP = 200

FAST_N_PATHS     = 500
FAST_N_BOOTSTRAP = 5

WINDOWS = [
    ("2025-07-01", "2025-12-31", "good_regime"),
    ("2026-01-01", "2026-03-26", "bad_regime"),
]

OUTPUT_ROOT = os.path.join(ROOT, "omega_data", "validation", "hifi_spot_check")
os.makedirs(OUTPUT_ROOT, exist_ok=True)


def _inject_nirv(n_paths: int, n_bootstrap: int):
    """Replace the cached NIRVModel instance in the validator module."""
    import eval.real_data_validation as rdv
    from nirv_model import NIRVModel
    rdv._nirv_model = NIRVModel(n_paths=n_paths, n_bootstrap=n_bootstrap)
    rdv._providers = {}           # also reset provider cache so LRU starts fresh
    logger.info(f"Injected NIRVModel(n_paths={n_paths}, n_bootstrap={n_bootstrap})")


def run_window(start: str, end: str, label: str,
               n_paths: int, n_bootstrap: int) -> Dict[str, Any]:
    """Run one HistoricalValidator window and return a result dict."""
    import eval.real_data_validation as rdv
    _inject_nirv(n_paths, n_bootstrap)

    out_dir = os.path.join(OUTPUT_ROOT, f"{label}_{n_paths}p_{n_bootstrap}b")
    os.makedirs(out_dir, exist_ok=True)

    validator = rdv.HistoricalValidator(mode="NIRV_ONLY", source="bhavcopy")

    t0 = time.time()
    summary = validator.run(
        start_date=start,
        end_date=end,
        dry_run=False,
        output_dir=out_dir,
    )
    elapsed = time.time() - t0

    import pandas as pd, numpy as np
    # Re-derive true win_rate and CE/PE split from the saved CSV
    csv_files = [f for f in os.listdir(out_dir) if f.startswith("trades_") and f.endswith(".csv")]
    if csv_files:
        df = pd.read_csv(os.path.join(out_dir, csv_files[0]))
        pnl = df['next_day_pnl_net'].dropna()
        true_win_rate = (pnl > 0).mean() * 100
        true_sharpe   = pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0.0
        true_avg_pnl  = pnl.mean()
        true_total_pnl = pnl.sum()

        ce = df[df['option_type']=='CE']['next_day_pnl_net'].dropna()
        pe = df[df['option_type']=='PE']['next_day_pnl_net'].dropna()
        ce_sharpe = ce.mean()/ce.std()*np.sqrt(252) if len(ce)>1 and ce.std()>0 else 0.0
        pe_sharpe = pe.mean()/pe.std()*np.sqrt(252) if len(pe)>1 and pe.std()>0 else 0.0
        sig_counts = df['signal'].value_counts().to_dict()
    else:
        true_win_rate = true_sharpe = true_avg_pnl = true_total_pnl = float('nan')
        ce_sharpe = pe_sharpe = float('nan')
        sig_counts = {}

    result = {
        "window":        f"{start} → {end}",
        "label":         label,
        "n_paths":       n_paths,
        "n_bootstrap":   n_bootstrap,
        "elapsed_s":     round(elapsed, 1),
        "verdict":       summary.verdict,
        "total_trades":  summary.total_trades,
        "sharpe":        summary.aggregate_sharpe_next_day,
        "true_sharpe":   round(true_sharpe, 3),
        "win_rate_csv":  round(true_win_rate, 1),
        "avg_pnl":       round(true_avg_pnl, 2),
        "total_pnl":     round(true_total_pnl, 2),
        "max_drawdown":  summary.max_drawdown,
        "ce_sharpe":     round(ce_sharpe, 3),
        "pe_sharpe":     round(pe_sharpe, 3),
        "signals":       sig_counts,
        "output_dir":    out_dir,
    }
    return result


def main():
    all_results = []

    for start, end, label in WINDOWS:
        logger.info(f"\n{'='*60}")
        logger.info(f"Window: {start} → {end}  ({label})")
        logger.info(f"{'='*60}")

        # ── High-fidelity run ──────────────────────────────────────
        logger.info(f"--- HIGH-FIDELITY: n_paths={HIFI_N_PATHS}, n_bootstrap={HIFI_N_BOOTSTRAP} ---")
        hifi = run_window(start, end, label,
                          n_paths=HIFI_N_PATHS,
                          n_bootstrap=HIFI_N_BOOTSTRAP)
        logger.info(f"  verdict={hifi['verdict']}  trades={hifi['total_trades']}"
                    f"  sharpe={hifi['true_sharpe']}  win%={hifi['win_rate_csv']}"
                    f"  total_pnl={hifi['total_pnl']:.0f}  elapsed={hifi['elapsed_s']}s")
        logger.info(f"  CE sharpe={hifi['ce_sharpe']}  PE sharpe={hifi['pe_sharpe']}"
                    f"  signals={hifi['signals']}")

        # ── Fast run (for direct comparison) ──────────────────────
        logger.info(f"--- FAST-VAL:      n_paths={FAST_N_PATHS}, n_bootstrap={FAST_N_BOOTSTRAP} ---")
        fast = run_window(start, end, label,
                          n_paths=FAST_N_PATHS,
                          n_bootstrap=FAST_N_BOOTSTRAP)
        logger.info(f"  verdict={fast['verdict']}  trades={fast['total_trades']}"
                    f"  sharpe={fast['true_sharpe']}  win%={fast['win_rate_csv']}"
                    f"  total_pnl={fast['total_pnl']:.0f}  elapsed={fast['elapsed_s']}s")
        logger.info(f"  CE sharpe={fast['ce_sharpe']}  PE sharpe={fast['pe_sharpe']}"
                    f"  signals={fast['signals']}")

        all_results.append({"hifi": hifi, "fast": fast})

    # ── Comparison summary ─────────────────────────────────────────────
    summary_path = os.path.join(OUTPUT_ROOT, "comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nComparison summary saved to {summary_path}")

    # ── Console report ─────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  HIGH-FIDELITY SPOT-CHECK COMPARISON")
    print("="*70)
    for r in all_results:
        h, fv = r["hifi"], r["fast"]
        print(f"\n  Window: {h['window']}  ({h['label']})")
        print(f"  {'Setting':<22}  {'Trades':>7}  {'Sharpe':>7}  {'Win%':>6}  {'AvgP&L':>9}  {'TotalP&L':>12}")
        print(f"  {'─'*22}  {'─'*7}  {'─'*7}  {'─'*6}  {'─'*9}  {'─'*12}")
        for tag, row in [("HiFi (10k/200)", h), ("Fast (500/5) ", fv)]:
            print(f"  {tag:<22}  {row['total_trades']:>7}  "
                  f"{row['true_sharpe']:>7.3f}  {row['win_rate_csv']:>5.1f}%"
                  f"  {row['avg_pnl']:>9.2f}  {row['total_pnl']:>12.0f}")
        # Delta
        dsharpe = h['true_sharpe'] - fv['true_sharpe']
        dpnl    = h['total_pnl']   - fv['total_pnl']
        print(f"  {'Δ (HiFi − Fast)':<22}  {'':>7}  {dsharpe:>+7.3f}  {'':>6}  {'':>9}  {dpnl:>+12.0f}")
        print(f"  CE: HiFi={h['ce_sharpe']:+.3f}  Fast={fv['ce_sharpe']:+.3f}   "
              f"PE: HiFi={h['pe_sharpe']:+.3f}  Fast={fv['pe_sharpe']:+.3f}")
    print("="*70)


if __name__ == "__main__":
    main()
