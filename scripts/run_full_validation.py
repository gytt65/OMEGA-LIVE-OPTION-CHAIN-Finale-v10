#!/usr/bin/env python3
"""
scripts/run_full_validation.py — Batch runner for 2-year NIRV validation
=========================================================================

Splits the 2024-01-01 → 2026-03-26 period into 6-month batches, runs each
batch via HistoricalValidator, saves per-batch artifacts, then aggregates
into a single summary printed to stdout.

Usage:
    python scripts/run_full_validation.py
    python scripts/run_full_validation.py --start 2024-01-01 --end 2026-03-26
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "logs" / "full_validation.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("batch_val")


# ── Helpers ────────────────────────────────────────────────────────────────

def _six_month_windows(start: datetime.date, end: datetime.date):
    """Yield (window_start, window_end) pairs of ~6-month slices."""
    cur = start
    while cur <= end:
        # End of six-month slice
        if cur.month <= 6:
            w_end = datetime.date(cur.year, 6, 30)
        else:
            w_end = datetime.date(cur.year, 12, 31)
        w_end = min(w_end, end)
        yield cur, w_end
        cur = w_end + datetime.timedelta(days=1)


def _compute_sharpe(pnls):
    arr = np.array(pnls, dtype=float)
    if len(arr) < 2 or arr.std() == 0:
        return 0.0
    return float(arr.mean() / arr.std() * np.sqrt(252))


def _max_drawdown(pnls):
    if not pnls:
        return 0.0
    cumulative = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumulative)
    dd = peak - cumulative
    return float(dd.max()) if len(dd) > 0 else 0.0


# ── Batch runner ───────────────────────────────────────────────────────────

def run_batches(
    start: datetime.date,
    end: datetime.date,
    output_dir: Path,
    source: str = "bhavcopy",
) -> list[dict]:
    """Run one validation per 6-month window; return list of summary dicts."""
    from eval.real_data_validation import HistoricalValidator

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    windows = list(_six_month_windows(start, end))

    for i, (ws, we) in enumerate(windows, 1):
        log.info(f"=== Batch {i}/{len(windows)}: {ws} → {we} ===")
        batch_out = str(output_dir / f"batch_{ws}_{we}")
        v = HistoricalValidator(mode="NIRV_ONLY", source=source)
        try:
            summary = v.run(
                start_date=ws.isoformat(),
                end_date=we.isoformat(),
                dry_run=False,
                output_dir=batch_out,
            )
            log.info(
                f"  Batch result: verdict={summary.verdict}  "
                f"trades={summary.total_trades}  "
                f"sharpe={summary.aggregate_sharpe_next_day:.3f}"
            )
            results.append({
                "window_start": ws.isoformat(),
                "window_end": we.isoformat(),
                "verdict": summary.verdict,
                "trades": summary.total_trades,
                "sharpe": summary.aggregate_sharpe_next_day,
                "win_rate": summary.aggregate_win_rate,
                "avg_pnl": summary.aggregate_avg_pnl,
                "total_pnl": summary.aggregate_total_pnl,
                "max_drawdown": summary.max_drawdown,
                "batch_out": batch_out,
            })
        except Exception as e:
            log.error(f"  Batch {ws}→{we} failed: {e}")
            results.append({
                "window_start": ws.isoformat(),
                "window_end": we.isoformat(),
                "verdict": "ERROR",
                "trades": 0,
                "sharpe": 0.0,
                "error": str(e),
            })
        # Force GC between batches to keep RAM low
        import gc
        gc.collect()

    return results


def aggregate_batches(results: list[dict]) -> dict:
    """Aggregate per-batch summaries into a single validation summary."""
    all_trades_frames = []
    total_trades = 0
    all_pnls: list[float] = []

    for r in results:
        total_trades += r.get("trades", 0)
        # Try to load per-trade CSV from batch output
        batch_path = r.get("batch_out", "")
        if batch_path:
            ws, we = r["window_start"], r["window_end"]
            tag = f"NIRV_ONLY_{ws}_{we}"
            csv_path = Path(batch_path) / f"trades_{tag}.csv"
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    if "next_day_pnl_net" in df.columns:
                        pnls = df["next_day_pnl_net"].dropna().tolist()
                        all_pnls.extend(pnls)
                    all_trades_frames.append(df)
                except Exception:
                    pass

    if all_pnls:
        agg_sharpe = _compute_sharpe(all_pnls)
        win_rate = float(sum(1 for p in all_pnls if p > 0) / len(all_pnls) * 100)
        avg_pnl = float(np.mean(all_pnls))
        total_pnl = float(np.sum(all_pnls))
        mdd = _max_drawdown(all_pnls)
    else:
        agg_sharpe = win_rate = avg_pnl = total_pnl = mdd = 0.0

    # Determine verdict
    active = [r for r in results if r.get("verdict") not in ("FAIL_LOW_COVERAGE", "ERROR", "FAIL_LOW_SHARPE")]
    if total_trades == 0:
        verdict = "FAIL_LOW_COVERAGE"
    elif agg_sharpe < 0.5:
        verdict = "FAIL_LOW_SHARPE"
    elif len(active) < len(results) // 2:
        verdict = "FAIL_UNSTABLE"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "total_trades": total_trades,
        "aggregate_sharpe_next_day": round(agg_sharpe, 3),
        "aggregate_win_rate": round(win_rate, 1),
        "aggregate_avg_pnl": round(avg_pnl, 2),
        "aggregate_total_pnl": round(total_pnl, 2),
        "max_drawdown": round(mdd, 2),
        "windows": results,
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end",   default="2026-03-26")
    ap.add_argument("--output-dir", default="omega_data/validation/full_run")
    ap.add_argument("--source", default="bhavcopy")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)

    start = datetime.date.fromisoformat(args.start)
    end   = datetime.date.fromisoformat(args.end)
    out   = ROOT / args.output_dir

    log.info(f"Starting batch validation: {start} → {end}")
    batch_results = run_batches(start, end, out, source=args.source)
    agg = aggregate_batches(batch_results)

    # Save aggregate summary
    summary_path = out / "aggregate_summary.json"
    with open(summary_path, "w") as f:
        json.dump(agg, f, indent=2)
    log.info(f"Aggregate summary saved to {summary_path}")

    print()
    print("=" * 60)
    print("  FULL VALIDATION RESULT (2024-01-01 → 2026-03-26)")
    print("=" * 60)
    print(f"  VERDICT        : {agg['verdict']}")
    print(f"  Total trades   : {agg['total_trades']}")
    print(f"  Net Sharpe     : {agg['aggregate_sharpe_next_day']:.3f}")
    print(f"  Win rate       : {agg['aggregate_win_rate']:.1f}%")
    print(f"  Avg P&L/trade  : Rs {agg['aggregate_avg_pnl']:.2f}")
    print(f"  Total P&L      : Rs {agg['aggregate_total_pnl']:.0f}")
    print(f"  Max drawdown   : Rs {agg['max_drawdown']:.0f}")
    print()
    print("  Per-batch breakdown:")
    for r in batch_results:
        print(
            f"    {r['window_start']} → {r['window_end']}: "
            f"verdict={r['verdict']}  trades={r['trades']}  "
            f"sharpe={r.get('sharpe', 0):.3f}"
        )
    print("=" * 60)
